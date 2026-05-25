// main.cc (REALTIME - PipeLine)
// BoTSORT + piece counting (LOGIC V1) + OVERLAP DETECT + ALIAS MERGE + TIME (NTP/RTC)
// + LIVE NDJSON (append-only, minimal per-piece lines) + TIME rotation to /results + reset live (EMPTY)
//
// Piece logic (FROM V1):
//  - in_progress uses: life >= MIN_FINISH_FRAMES AND ds < DISAPPEAR_THRESHOLD AND NOT finished_archive
//  - finished_archive marked when ds == DISAPPEAR_THRESHOLD (can be canceled if reappears)
//
// NDJSON logic (PROD FINAL):
//  - NO skeleton line at start (live is EMPTY)
//  - Append ONLY when a piece is CONFIRMED finished (avoid cancel-after-emit)
//  - One NDJSON line per confirmed finished piece
//  - Each line contains ONLY:
//      {"mp4_path","decoder_fps","pieces_finies","finished_pieces":[{id,time_s,first_seen_time,last_seen_time}]}
//  - NO epoch_ms, NO frames, NO event, NO finished_* duplicated fields
//
// PROD rotation by time:
//  - Every X seconds: if live has data -> copy live -> results/piece_count_YYYY-MM-DD_HH-MM-SS.ndjson
//  - Then reset live to EMPTY
//
// Track ONLY class "Object" (class_id = 2)
// Detect + draw ONLY (Hands=0, Multiobjects=1) with filtering:
//  - Multiobjects: draw ONLY top-1 per frame (after NMS)
//  - Hands: draw ONLY top-2 per frame, non-overlapping (NMS + pair IoU rule)

#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <errno.h>
#include <string.h>
#include <iostream>
#include <thread>
#include <atomic>

#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <algorithm>
#include <cmath>

#include <fstream>
#include <sstream>
#include <iomanip>
#include <chrono>
#include <sys/stat.h>
#include <sys/types.h>
#include <fcntl.h>
#include <time.h>

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include "setting.h"
#include "video_stream_pipeline.h"
#include "video_pipeline.h"
#include "ai_utils.h"
#include "yolov8_det.h"
#include "feature.h"
#include "BoTSORT.h"

using std::cout;
using std::endl;
using std::cerr;

std::atomic<bool> isp_stop(false);

// ======== CLASSES ========
static constexpr int NUM_CLASSES = 3;

static inline const char* class_name(int cid)
{
    switch (cid)
    {
        case 0: return "Hands";
        case 1: return "Multiobjects";
        case 2: return "Object";
        default:return "Unknown";
    }
}

static inline cv::Scalar class_color(int cid)
{
    switch (cid)
    {
        case 0: return cv::Scalar(0, 255, 0, 255);
        case 1: return cv::Scalar(255, 0, 0, 255);
        case 2: return cv::Scalar(0, 0, 255, 255);
        default:return cv::Scalar(255, 255, 255, 255);
    }
}

/* ============================================================
   PIECE COUNTING CONFIG (V1 LOGIC)
   ============================================================ */
static constexpr int   MIN_FRAMES          = 10;
static constexpr float MIN_FINISH_SECONDS  = 3.0f;
static constexpr int   DISAPPEAR_THRESHOLD = 3;

static constexpr int GC_COUNTED_STREAK   = 5  * DISAPPEAR_THRESHOLD;
static constexpr int GC_UNCOUNTED_STREAK = 20 * DISAPPEAR_THRESHOLD;

// Confirm finish after extra disappearance frames (avoid cancel-after-emit)
static constexpr int FINISH_CONFIRM_EXTRA_FRAMES = 2 * DISAPPEAR_THRESHOLD; // 6 frames extra

/* ============================================================
   PROD ROTATION BY TIME (to /results)
   ============================================================ */
static constexpr int RESULTS_ROTATE_SECONDS = 300; // change as you want (ex: 300 = 5min)

/* ============================================================
   OVERLAP / ALIAS CONFIG
   ============================================================ */
static constexpr float OVERLAP_IOU_THRESH = 0.1f;
static constexpr int   OVERLAP_LOOKBACK   = 2 * DISAPPEAR_THRESHOLD;
static constexpr int   OVERLAP_MSG_TTL    = 20;

/* ============================================================
   DETECTION FILTERING CONFIG (Hands & Multiobjects)
   ============================================================ */
static constexpr float HANDS_NMS_IOU       = 0.45f;
static constexpr float MULTI_NMS_IOU       = 0.45f;
static constexpr float HANDS_PAIR_MAX_IOU  = 0.30f;

static constexpr int   MULTI_MAX_PER_FRAME = 1;
static constexpr int   HANDS_MAX_PER_FRAME = 2;

/* ============================================================
   IoU
   ============================================================ */
static inline float iou_rect(const cv::Rect2f& a, const cv::Rect2f& b)
{
    const float x1 = std::max(a.x, b.x);
    const float y1 = std::max(a.y, b.y);
    const float x2 = std::min(a.x + a.width,  b.x + b.width);
    const float y2 = std::min(a.y + a.height, b.y + b.height);

    const float w = x2 - x1;
    const float h = y2 - y1;
    if (w <= 0.f || h <= 0.f) return 0.f;

    const float inter = w * h;
    const float areaA = a.width * a.height;
    const float areaB = b.width * b.height;
    const float uni = areaA + areaB - inter;
    if (uni <= 0.f) return 0.f;

    return inter / uni;
}

/* ============================================================
   TIME HELPERS
   ============================================================ */
static inline long long wall_epoch_ms()
{
    time_t t = ::time(nullptr);
    if (t <= 0) return 0;
    return (long long)t * 1000LL;
}

static inline std::string format_epoch_local(long long epoch_ms)
{
    if (epoch_ms <= 0) return std::string("");
    time_t sec = (time_t)(epoch_ms / 1000LL);

    struct tm tmv;
    localtime_r(&sec, &tmv);

    char buf[32];
    strftime(buf, sizeof(buf), "%Y-%m-%d %H:%M:%S", &tmv);
    return std::string(buf);
}

/* ============================================================
   FILE HELPERS
   ============================================================ */
static inline bool dir_exists(const std::string& p)
{
    struct stat st;
    return (stat(p.c_str(), &st) == 0) && S_ISDIR(st.st_mode);
}

static inline std::string choose_output_dir()
{
    if (dir_exists("/sdcard")) return "/sdcard";
    if (dir_exists("/data"))   return "/data";
    return ".";
}

static inline std::string json_escape(const std::string& s)
{
    std::string o;
    o.reserve(s.size() + 16);
    for (char c : s)
    {
        switch (c)
        {
            case '\\': o += "\\\\"; break;
            case '"':  o += "\\\""; break;
            case '\n': o += "\\n";  break;
            case '\r': o += "\\r";  break;
            case '\t': o += "\\t";  break;
            default:   o += c;      break;
        }
    }
    return o;
}

static inline bool ensure_dir(const std::string& p)
{
    struct stat st;
    if (stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) return true;
    if (::mkdir(p.c_str(), 0755) == 0) return true;
    if (errno == EEXIST) return true;
    return false;
}

static inline long long file_size_bytes(const std::string& path)
{
    struct stat st;
    if (stat(path.c_str(), &st) != 0) return 0;
    return (long long)st.st_size;
}

// ✅ filename readable on Windows (no ':'), ex: 2026-02-24_10-27-13
static inline std::string timestamp_readable_for_filename()
{
    time_t t = ::time(nullptr);
    struct tm tmv;
    localtime_r(&t, &tmv);
    char buf[32];
    strftime(buf, sizeof(buf), "%Y-%m-%d_%H-%M-%S", &tmv);
    return std::string(buf);
}

static inline bool copy_file_to(const std::string& src, const std::string& dst)
{
    int fds = ::open(src.c_str(), O_RDONLY);
    if (fds < 0) return false;

    int fdd = ::open(dst.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fdd < 0) { ::close(fds); return false; }

    char buf[8192];
    while (true)
    {
        ssize_t r = ::read(fds, buf, sizeof(buf));
        if (r < 0)
        {
            if (errno == EINTR) continue;
            ::close(fds); ::close(fdd);
            return false;
        }
        if (r == 0) break;

        const char* p = buf;
        ssize_t left = r;
        while (left > 0)
        {
            ssize_t w = ::write(fdd, p, (size_t)left);
            if (w < 0)
            {
                if (errno == EINTR) continue;
                ::close(fds); ::close(fdd);
                return false;
            }
            p += w;
            left -= w;
        }
    }

    ::fsync(fdd);
    ::close(fds);
    ::close(fdd);
    return true;
}

/* ============================================================
   NDJSON FILE HELPERS (append-only + fsync)
   ============================================================ */
static inline bool reset_ndjson_file(const std::string& path)
{
    int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return false;
    ::fsync(fd);
    ::close(fd);
    return true;
}

static inline bool append_ndjson_line(const std::string& path, const std::string& json_one_line)
{
    int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_APPEND, 0644);
    if (fd < 0) return false;

    std::string line = json_one_line;
    line.push_back('\n');

    const char* buf = line.c_str();
    size_t left = line.size();

    while (left > 0)
    {
        ssize_t n = ::write(fd, buf, left);
        if (n < 0)
        {
            if (errno == EINTR) continue;
            ::close(fd);
            return false;
        }
        buf  += (size_t)n;
        left -= (size_t)n;
    }

    ::fsync(fd);
    ::close(fd);
    return true;
}

/* ============================================================
   PIECE RECORD (internal)
   ============================================================ */
struct PieceRec
{
    int id = -1;
    float time_s = 0.f;

    long long first_seen_epoch_ms = 0;
    long long last_seen_epoch_ms  = 0;

    int first_seen_frame = -1; // internal only
    int last_seen_frame  = -1; // internal only
};

/* ============================================================
   NDJSON builder (minimal per-piece)
   ============================================================ */
static inline std::string build_ndjson_one_line_for_piece(
    const std::string& source_name,
    int frame_rate,
    int pieces_finies_total,
    const PieceRec& p
)
{
    const std::string fst = format_epoch_local(p.first_seen_epoch_ms);
    const std::string lst = format_epoch_local(p.last_seen_epoch_ms);

    std::ostringstream js;
    js << "{";
    js << "\"mp4_path\":\"" << json_escape(source_name) << "\",";
    js << "\"decoder_fps\":" << frame_rate << ",";
    js << "\"pieces_finies\":" << pieces_finies_total << ",";
    js << "\"finished_pieces\":[{";
    js << "\"id\":" << p.id << ",";
    js << "\"time_s\":" << std::fixed << std::setprecision(3) << p.time_s << ",";
    js << "\"first_seen_time\":\"" << json_escape(fst) << "\",";
    js << "\"last_seen_time\":\""  << json_escape(lst) << "\"";
    js << "}]";
    js << "}";
    return js.str();
}

/* ============================================================
   PROD rotation to /results + reset live to EMPTY
   ============================================================ */
static inline void init_live_ndjson_empty(const std::string& live_path)
{
    if (!reset_ndjson_file(live_path))
        std::cerr << "[LIVE] Failed reset: " << live_path << std::endl;
}

static inline void rotate_live_to_results(
    const std::string& live_path,
    const std::string& results_dir
)
{
    (void)ensure_dir(results_dir);

    // ✅ if live is empty -> do NOT create empty result file
    long long sz = file_size_bytes(live_path);
    if (sz <= 0)
    {
        // keep live empty
        init_live_ndjson_empty(live_path);
        return;
    }

    std::string ts = timestamp_readable_for_filename();
    std::string out = results_dir + "/piece_count_" + ts + ".ndjson";

    if (!copy_file_to(live_path, out))
    {
        std::cerr << "[RESULTS] copy failed: " << live_path
                  << " -> " << out << " (" << strerror(errno) << ")\n";
        return;
    }

    std::cout << "[RESULTS] created: " << out << std::endl;

    // reset live: EMPTY after rotation
    init_live_ndjson_empty(live_path);
}

/* ============================================================
   ERASE ONLY TRACKER STATE (GC OK)
   ============================================================ */
static inline void erase_id_state(
    int id,
    std::unordered_map<int,int>  &track_lifetime,
    std::unordered_map<int,int>  &first_frame,
    std::unordered_map<int,int>  &last_frame,
    std::unordered_map<int,int>  &disappearance_streak,
    std::unordered_map<int,cv::Rect2f> &last_bbox_ai,
    std::unordered_map<int,int>  &last_seen_frame,
    std::unordered_map<int,float>& last_time_sec
)
{
    track_lifetime.erase(id);
    first_frame.erase(id);
    last_frame.erase(id);
    disappearance_streak.erase(id);
    last_bbox_ai.erase(id);
    last_seen_frame.erase(id);
    last_time_sec.erase(id);
}

/* ============================================================
   UNION-FIND (raw_id -> canonical_id) for ALIAS
   ============================================================ */
static inline int uf_find(int x, std::unordered_map<int,int>& parent)
{
    auto it = parent.find(x);
    if (it == parent.end())
    {
        parent[x] = x;
        return x;
    }
    if (it->second == x) return x;
    it->second = uf_find(it->second, parent);
    return it->second;
}

static inline void uf_union_keep_prev(
    int new_raw_id,
    int prev_canon_id,
    std::unordered_map<int,int>& parent
)
{
    int r_new  = uf_find(new_raw_id, parent);
    int r_prev = uf_find(prev_canon_id, parent);
    if (r_new == r_prev) return;
    parent[r_new] = r_prev;
}

/* ============================================================
   SIMPLE NMS for detections (class 0/1)
   ============================================================ */
struct SimpleDet
{
    int class_id = -1;
    float conf = 0.f;
    cv::Rect2f bbox;
};

static inline std::vector<SimpleDet> nms_dets(std::vector<SimpleDet> dets, float iou_thr)
{
    std::vector<SimpleDet> out;
    if (dets.empty()) return out;

    std::sort(dets.begin(), dets.end(),
              [](const SimpleDet& a, const SimpleDet& b){ return a.conf > b.conf; });

    std::vector<char> suppressed(dets.size(), 0);

    for (size_t i = 0; i < dets.size(); ++i)
    {
        if (suppressed[i]) continue;
        out.push_back(dets[i]);

        for (size_t j = i + 1; j < dets.size(); ++j)
        {
            if (suppressed[j]) continue;
            if (iou_rect(dets[i].bbox, dets[j].bbox) > iou_thr)
                suppressed[j] = 1;
        }
    }
    return out;
}

/* ============================================================
   USAGE
   ============================================================ */
void print_usage(const char *name)
{
    cout << "Usage:\n  " << name
         << " <yolov8_kmodel> <score_thres> <nms_thres>"
         << " <feature_kmodel>"
         << " <track_high_thresh> <track_low_thresh> <new_track_thresh>"
         << " <frame_buffer> <match_thresh> <proximity_thresh> <appearance_thresh>"
         << " <lambda> <debug_mode> <video_path>\n\n";
}

/* ============================================================
   REALTIME PROCESS
   ============================================================ */
template <typename T>
void process_pipeline(char *argv[], T& pl)
{
    const int debug_mode = atoi(argv[13]);
    string video_path = argv[14];

    FrameCHWSize image_size = {AI_FRAME_CHANNEL, AI_FRAME_HEIGHT, AI_FRAME_WIDTH};
    cv::Mat draw_frame(OSD_HEIGHT, OSD_WIDTH, CV_8UC4, cv::Scalar(0, 0, 0, 0));

    runtime_tensor input_tensor;
    dims_t in_shape { 1, AI_FRAME_CHANNEL, AI_FRAME_HEIGHT, AI_FRAME_WIDTH };

    pl.Create();

    DumpRes dump_res;
    std::vector<YOLOBbox> det_results;

    YOLOv8Det yolo_det_app(argv[1], atof(argv[2]), atof(argv[3]), image_size, debug_mode);
    Feature feature_app(argv[4], image_size, debug_mode);

    bool  reid_enabled      = true;
    float track_high_thresh = atof(argv[5]);
    float track_low_thresh  = atof(argv[6]);
    float new_track_thresh  = atof(argv[7]);
    long  track_buffer      = atol(argv[8]);
    float match_thresh      = atof(argv[9]);
    float proximity_thresh  = atof(argv[10]);
    float appearance_thresh = atof(argv[11]);
    float lambda            = atof(argv[12]);

    // Real-time assumed FPS
    const int frame_rate = 30;

    const float fps_nominal = (frame_rate > 0) ? (float)frame_rate : 25.0f;
    const int MIN_FINISH_FRAMES = std::max(MIN_FRAMES, (int)std::ceil(MIN_FINISH_SECONDS * fps_nominal));

    BoTSORT tracker(
        reid_enabled,
        track_high_thresh,
        track_low_thresh,
        new_track_thresh,
        track_buffer,
        match_thresh,
        proximity_thresh,
        appearance_thresh,
        frame_rate,
        lambda
    );

    // ===== State maps (KEYED BY CANONICAL ID) =====
    std::unordered_map<int,int>  track_lifetime;
    std::unordered_map<int,int>  first_frame;
    std::unordered_map<int,int>  last_frame;
    std::unordered_map<int,int>  disappearance_streak;

    std::unordered_map<int,cv::Rect2f> last_bbox_ai;
    std::unordered_map<int,int>        last_seen_frame;

    std::unordered_map<int,float> last_time_sec;
    std::unordered_map<int,float> raw_time_offset;

    std::unordered_map<int,float> finished_archive_sec; // V1 (can be canceled)
    std::unordered_map<int,float> finished_all_sec;     // confirmed finished (append-only)

    // time bookkeeping (needed to output first_seen_time / last_seen_time)
    std::unordered_map<int,long long> first_seen_epoch_ms;
    std::unordered_map<int,long long> last_seen_epoch_ms;
    std::unordered_map<int,int>       first_seen_frame;
    std::unordered_map<int,int>       last_seen_frame_idx;

    std::unordered_map<int,int> uf_parent;
    std::unordered_set<int>     seen_raw_ids;

    int frame_idx = 0;

    std::string overlap_msg;
    int overlap_ttl = 0;

    const std::string out_dir      = choose_output_dir();
    const std::string live_ndjson  = out_dir + "/piece_count_live.ndjson";
    const std::string results_dir  = out_dir + "/results";
    (void)ensure_dir(results_dir);

    const std::string source_name = "realtime";

    // ✅ live starts EMPTY (no skeleton)
    init_live_ndjson_empty(live_ndjson);

    // timer for PROD rotation
    time_t last_results_rotate = ::time(nullptr);

    struct RawObs
    {
        int raw_id = -1;
        cv::Rect2f bbox;
        float score = 0.f;
        float stay_time_s = 0.f;
    };

    struct Obs
    {
        int id = -1;               // canonical id
        cv::Rect2f bbox;
        float score = 0.f;
        float time_s = 0.f;        // canonical seconds
    };

    auto build_piece_from_id = [&](int id, float tsec)->PieceRec
    {
        PieceRec p;
        p.id = id;
        p.time_s = tsec;

        auto it1 = first_seen_epoch_ms.find(id);
        auto it2 = last_seen_epoch_ms.find(id);
        auto it3 = first_seen_frame.find(id);
        auto it4 = last_seen_frame_idx.find(id);

        if (it1 != first_seen_epoch_ms.end()) p.first_seen_epoch_ms = it1->second;
        if (it2 != last_seen_epoch_ms.end())  p.last_seen_epoch_ms  = it2->second;
        if (it3 != first_seen_frame.end())    p.first_seen_frame    = it3->second;
        if (it4 != last_seen_frame_idx.end()) p.last_seen_frame     = it4->second;
        return p;
    };

    // one NDJSON line per confirmed piece, minimal fields, finished_pieces contains ONLY that piece
    auto emit_ndjson_for_new_confirmed = [&](const std::vector<int>& newly_ids)
    {
        if (newly_ids.empty()) return;

        for (int fid : newly_ids)
        {
            auto it = finished_all_sec.find(fid);
            if (it == finished_all_sec.end()) continue;

            const int total_confirmed_now = (int)finished_all_sec.size();

            PieceRec p = build_piece_from_id(fid, it->second);

            std::string line = build_ndjson_one_line_for_piece(
                source_name, frame_rate, total_confirmed_now, p
            );

            if (!append_ndjson_line(live_ndjson, line))
            {
                std::cerr << "[NDJSON] Failed append(finished id=" << fid << "): "
                          << live_ndjson << std::endl;
            }
        }
    };

    while (!isp_stop.load())
    {
        ScopedTiming st("total time", debug_mode);

        if(pl.IsFinished()){
            isp_stop.store(true);
            break;
        }

        if(0 != pl.GetFrame(dump_res))
        {
            continue;
        }

        input_tensor = host_runtime_tensor::create(
            typecode_t::dt_uint8,
            in_shape,
            { (gsl::byte *)dump_res.virt_addr, compute_size(in_shape) },
            false,
            hrt::pool_shared,
            dump_res.phy_addr
        ).expect("cannot create input tensor");

        hrt::sync(input_tensor, sync_op_t::sync_write_back, true)
            .expect("sync write_back failed");

        det_results.clear();

        // Detection
        yolo_det_app.pre_process(input_tensor);
        yolo_det_app.inference();
        yolo_det_app.post_process(det_results);

        // Prepare detections for BoTSORT (ONLY class 2 = Object)
        std::vector<Detection> track_detections;
        track_detections.reserve(det_results.size());

        // Collect class 0/1 for drawing (with filtering)
        std::vector<SimpleDet> hands_raw;
        std::vector<SimpleDet> multi_raw;
        hands_raw.reserve(16);
        multi_raw.reserve(16);

        for (const YOLOBbox &res : det_results)
        {
            if (res.index < 0 || res.index >= NUM_CLASSES) continue;
            if (res.box.width < 8 || res.box.height < 8) continue;

            if (res.index == 2)
            {
                Detection det;
                det.bbox_tlwh = cv::Rect_<float>(
                    (float)res.box.x, (float)res.box.y,
                    (float)res.box.width, (float)res.box.height
                );
                det.confidence = res.confidence;
                det.class_id   = res.index;

                cv::Rect box = res.box;
                feature_app.pre_process(input_tensor, box);
                feature_app.inference();
                feature_app.get_feature(det.feature);

                track_detections.push_back(det);
            }
            else if (res.index == 0 || res.index == 1)
            {
                SimpleDet sd;
                sd.class_id = res.index;
                sd.conf = res.confidence;
                sd.bbox = cv::Rect2f((float)res.box.x, (float)res.box.y,
                                     (float)res.box.width, (float)res.box.height);
                if (res.index == 0) hands_raw.push_back(sd);
                else                multi_raw.push_back(sd);
            }
        }

        // Tracking
        std::vector<std::shared_ptr<Track>> tracks = tracker.track(track_detections);

        // Clear OSD frame
        draw_frame.setTo(cv::Scalar(0, 0, 0, 0));

        // ============================================================
        // FILTER & DRAW Hands/Multiobjects
        // ============================================================
        std::vector<SimpleDet> hands_nms = nms_dets(hands_raw, HANDS_NMS_IOU);
        std::vector<SimpleDet> multi_nms = nms_dets(multi_raw, MULTI_NMS_IOU);

        if ((int)multi_nms.size() > MULTI_MAX_PER_FRAME)
            multi_nms.resize(MULTI_MAX_PER_FRAME);

        std::vector<SimpleDet> hands_keep;
        hands_keep.reserve(HANDS_MAX_PER_FRAME);

        for (size_t i = 0; i < hands_nms.size() && (int)hands_keep.size() < HANDS_MAX_PER_FRAME; ++i)
        {
            const SimpleDet& cand = hands_nms[i];
            bool ok = true;
            for (const auto& kept : hands_keep)
            {
                if (iou_rect(cand.bbox, kept.bbox) > HANDS_PAIR_MAX_IOU)
                {
                    ok = false;
                    break;
                }
            }
            if (ok) hands_keep.push_back(cand);
        }

        auto draw_simple_det = [&](const SimpleDet& d)
        {
            cv::Scalar col = class_color(d.class_id);

            int x = int(d.bbox.x / image_size.width  * OSD_WIDTH);
            int y = int(d.bbox.y / image_size.height * OSD_HEIGHT);
            int w = int(d.bbox.width  / image_size.width  * OSD_WIDTH);
            int h = int(d.bbox.height / image_size.height * OSD_HEIGHT);

            if (w <= 0 || h <= 0) return;
            if (x < 0) x = 0;
            if (y < 0) y = 0;
            if (x + w > OSD_WIDTH)  w = OSD_WIDTH - x;
            if (y + h > OSD_HEIGHT) h = OSD_HEIGHT - y;

            cv::putText(draw_frame, class_name(d.class_id), cv::Point(x, y - 10),
                        cv::FONT_HERSHEY_SIMPLEX, 1.0, col, 2, cv::LINE_AA);
            cv::rectangle(draw_frame, cv::Rect(x, y, w, h), col, 2);
        };

        for (const auto& d : multi_nms) draw_simple_det(d);
        for (const auto& d : hands_keep) draw_simple_det(d);

        // ============================================================
        // 1) Collect raw observations (TRACKS)
        // ============================================================
        std::vector<RawObs> raw_obs;
        raw_obs.reserve(tracks.size());

        std::vector<int> new_raw_ids;
        new_raw_ids.reserve(tracks.size());

        for (const auto &t : tracks)
        {
            const int raw_id = t->track_id;

            std::vector<float> bbox_tlwh = t->get_tlwh();
            cv::Rect2f tr((float)bbox_tlwh[0], (float)bbox_tlwh[1],
                          (float)bbox_tlwh[2], (float)bbox_tlwh[3]);

            RawObs ro;
            ro.raw_id = raw_id;
            ro.bbox   = tr;
            ro.score  = t->get_score();
            ro.stay_time_s = t->stay_time;
            raw_obs.push_back(ro);

            if (seen_raw_ids.find(raw_id) == seen_raw_ids.end())
                new_raw_ids.push_back(raw_id);

            uf_find(raw_id, uf_parent);
            if (raw_time_offset.find(raw_id) == raw_time_offset.end())
                raw_time_offset[raw_id] = 0.f;
        }

        // ============================================================
        // 2) OVERLAP DETECTOR + ALIAS + TIME ALIGN
        // ============================================================
        for (int nid : new_raw_ids)
        {
            bool found = false;
            cv::Rect2f new_box;
            float best_score = -1.f;
            float new_raw_time = 0.f;

            for (const auto &ro : raw_obs)
            {
                if (ro.raw_id != nid) continue;
                if (ro.score > best_score)
                {
                    best_score = ro.score;
                    new_box = ro.bbox;
                    new_raw_time = ro.stay_time_s;
                    found = true;
                }
            }
            if (!found) continue;

            int best_prev = -1;     // canonical id
            float best_iou = 0.f;

            for (const auto &kv : last_bbox_ai)
            {
                const int pid = kv.first; // canonical
                auto itlf = last_seen_frame.find(pid);
                if (itlf == last_seen_frame.end()) continue;
                if (frame_idx - itlf->second > OVERLAP_LOOKBACK) continue;

                float iou = iou_rect(new_box, kv.second);
                if (iou > best_iou)
                {
                    best_iou = iou;
                    best_prev = pid;
                }
            }

            if (best_prev >= 0 && best_iou >= OVERLAP_IOU_THRESH)
            {
                std::cout << "[OVERLAP] frame=" << frame_idx
                          << " prev_id=" << best_prev
                          << " -> new_raw_id=" << nid
                          << " IoU=" << best_iou << "\n";

                overlap_msg = cv::format("OVERLAP prev %d -> new %d | IoU=%.2f",
                                         best_prev, nid, best_iou);
                overlap_ttl = OVERLAP_MSG_TTL;

                uf_union_keep_prev(nid, best_prev, uf_parent);

                float prev_t = 0.f;
                auto itpt = last_time_sec.find(best_prev);
                if (itpt != last_time_sec.end()) prev_t = itpt->second;

                float off = prev_t - new_raw_time;
                if (off < 0.f) off = 0.f;
                raw_time_offset[nid] = off;

                std::cout << "[ALIAS] raw=" << nid
                          << " -> canon=" << best_prev
                          << " | time_align offset=" << off
                          << " (prev_t=" << prev_t
                          << ", raw_t=" << new_raw_time << ")\n";
            }
        }

        for (const auto &ro : raw_obs)
            seen_raw_ids.insert(ro.raw_id);

        // ============================================================
        // 3) Build CURRENT observations (canonical ids)
        // ============================================================
        std::unordered_map<int, Obs> obs_current;
        std::unordered_set<int> ids_current;

        for (const auto &ro : raw_obs)
        {
            int canon = uf_find(ro.raw_id, uf_parent);

            float off = 0.f;
            auto ito = raw_time_offset.find(ro.raw_id);
            if (ito != raw_time_offset.end()) off = ito->second;

            float aligned_time = ro.stay_time_s + off;

            float &ct = last_time_sec[canon];
            if (aligned_time > ct) ct = aligned_time;

            auto it = obs_current.find(canon);
            if (it == obs_current.end() || ro.score > it->second.score)
            {
                Obs ob;
                ob.id = canon;
                ob.bbox = ro.bbox;
                ob.score = ro.score;
                ob.time_s = ct;
                obs_current[canon] = ob;
            }
            else
            {
                it->second.time_s = last_time_sec[canon];
            }

            ids_current.insert(canon);
        }

        // ============================================================
        // 4) Update per-canonical state + V1 cancel-finish-on-reappear
        // ============================================================
        const long long now_epoch_ms = wall_epoch_ms();

        for (int id : ids_current)
        {
            if (first_frame.find(id) == first_frame.end())
            {
                first_frame[id] = frame_idx;
                track_lifetime[id] = 0;
                last_frame[id] = frame_idx;
                disappearance_streak[id] = 0;
            }

            track_lifetime[id] += 1;
            last_frame[id] = frame_idx;
            disappearance_streak[id] = 0;

            auto itob = obs_current.find(id);
            if (itob != obs_current.end())
            {
                last_bbox_ai[id] = itob->second.bbox;
                last_seen_frame[id] = frame_idx;
            }

            // First/Last appearance time (needed for NDJSON)
            if (first_seen_frame.find(id) == first_seen_frame.end())
            {
                first_seen_frame[id] = frame_idx;
                first_seen_epoch_ms[id] = now_epoch_ms;
            }
            last_seen_frame_idx[id] = frame_idx;
            last_seen_epoch_ms[id] = now_epoch_ms;

            // V1 behavior: if marked finished in archive but reappears -> cancel it
            // BUT: only if not yet confirmed (not in finished_all_sec)
            auto itfin = finished_archive_sec.find(id);
            if (itfin != finished_archive_sec.end())
            {
                if (finished_all_sec.find(id) == finished_all_sec.end())
                    finished_archive_sec.erase(id);
            }
        }

        // ============================================================
        // 5) Disappearance update + mark FINISHED (V1) + confirm -> NDJSON
        // ============================================================
        std::vector<int> all_ids;
        all_ids.reserve(track_lifetime.size());
        for (const auto &kv : track_lifetime) all_ids.push_back(kv.first);

        std::vector<int> newly_confirmed_ids;
        newly_confirmed_ids.reserve(4);

        for (int id : all_ids)
        {
            if (ids_current.find(id) == ids_current.end())
            {
                disappearance_streak[id] += 1;

                // V1 finish mark at exactly DISAPPEAR_THRESHOLD (can be canceled later if reappears)
                if (disappearance_streak[id] == DISAPPEAR_THRESHOLD)
                {
                    float tsec = 0.f;
                    auto itt = last_time_sec.find(id);
                    if (itt != last_time_sec.end()) tsec = itt->second;

                    if (finished_archive_sec.find(id) == finished_archive_sec.end() &&
                        track_lifetime[id] >= MIN_FINISH_FRAMES &&
                        tsec >= MIN_FINISH_SECONDS)
                    {
                        finished_archive_sec[id] = tsec;
                    }
                }

                // Confirm finish for NDJSON only after extra disappearance frames
                if (finished_archive_sec.find(id) != finished_archive_sec.end() &&
                    finished_all_sec.find(id) == finished_all_sec.end() &&
                    disappearance_streak[id] >= (DISAPPEAR_THRESHOLD + FINISH_CONFIRM_EXTRA_FRAMES))
                {
                    finished_all_sec[id] = finished_archive_sec[id];
                    newly_confirmed_ids.push_back(id);
                }
            }
        }

        emit_ndjson_for_new_confirmed(newly_confirmed_ids);

        // ============================================================
        // 6) Garbage collection (only tracker state)
        // ============================================================
        for (int id : all_ids)
        {
            int ds = 0;
            auto itds = disappearance_streak.find(id);
            if (itds != disappearance_streak.end()) ds = itds->second;

            const bool is_finished_any =
                (finished_archive_sec.find(id) != finished_archive_sec.end()) ||
                (finished_all_sec.find(id) != finished_all_sec.end());

            if (is_finished_any && ds > GC_COUNTED_STREAK)
            {
                erase_id_state(id, track_lifetime, first_frame, last_frame, disappearance_streak,
                               last_bbox_ai, last_seen_frame, last_time_sec);
                // keep first/last seen maps for NDJSON correctness
            }
            else if (!is_finished_any && ds > GC_UNCOUNTED_STREAK)
            {
                auto itlife = track_lifetime.find(id);
                if (itlife != track_lifetime.end() && itlife->second < MIN_FINISH_FRAMES)
                {
                    erase_id_state(id, track_lifetime, first_frame, last_frame, disappearance_streak,
                                   last_bbox_ai, last_seen_frame, last_time_sec);

                    // also drop time/frames for noise IDs
                    first_seen_epoch_ms.erase(id);
                    last_seen_epoch_ms.erase(id);
                    first_seen_frame.erase(id);
                    last_seen_frame_idx.erase(id);
                }
            }
        }

        // ============================================================
        // 7) Draw tracking results (canonical id + seconds)
        // ============================================================
        const int cid = 2;
        cv::Scalar col = class_color(cid);

        for (const auto &kv : obs_current)
        {
            const Obs &ob = kv.second;
            const cv::Rect2f &tr = ob.bbox;

            int x = int(tr.x / image_size.width  * OSD_WIDTH);
            int y = int(tr.y / image_size.height * OSD_HEIGHT);
            int w = int(tr.width  / image_size.width  * OSD_WIDTH);
            int h = int(tr.height / image_size.height * OSD_HEIGHT);

            if (w <= 0 || h <= 0) continue;
            if (x < 0) x = 0;
            if (y < 0) y = 0;
            if (x + w > OSD_WIDTH)  w = OSD_WIDTH - x;
            if (y + h > OSD_HEIGHT) h = OSD_HEIGHT - y;

            int text_y = y + h + 25;
            if (text_y > OSD_HEIGHT - 5) text_y = y + h - 10;

            std::string id_txt = cv::format("%s ID:%d time:%.2fs", class_name(cid), ob.id, ob.time_s);

            cv::putText(draw_frame, id_txt, cv::Point(x, text_y),
                        cv::FONT_HERSHEY_SIMPLEX, 0.8, col, 2, cv::LINE_AA);

            cv::rectangle(draw_frame, cv::Rect(x, y, w, h), col, 2);
        }

        // ============================================================
        // 8) HUD counters (V1 logic)
        // ============================================================
        int in_progress_now = 0;
        for (const auto &kv : track_lifetime)
        {
            int id = kv.first;
            int life = kv.second;

            int ds = 0;
            auto itds = disappearance_streak.find(id);
            if (itds != disappearance_streak.end()) ds = itds->second;

            bool is_finished_archive = (finished_archive_sec.find(id) != finished_archive_sec.end());
            if (!is_finished_archive && life >= MIN_FINISH_FRAMES && ds < DISAPPEAR_THRESHOLD)
                in_progress_now++;
        }

        const int finished_count_live = (int)finished_archive_sec.size();

        cv::putText(draw_frame,
                    cv::format("Pieces finies: %d", finished_count_live),
                    cv::Point(15, 30),
                    cv::FONT_HERSHEY_SIMPLEX,
                    1.0,
                    cv::Scalar(255, 255, 255, 255),
                    2,
                    cv::LINE_AA);

        cv::putText(draw_frame,
                    cv::format("Pieces en cours: %d", in_progress_now),
                    cv::Point(15, 65),
                    cv::FONT_HERSHEY_SIMPLEX,
                    0.9,
                    cv::Scalar(255, 255, 255, 255),
                    2,
                    cv::LINE_AA);

        if (overlap_ttl > 0 && !overlap_msg.empty())
        {
            cv::putText(draw_frame,
                        overlap_msg,
                        cv::Point(15, 100),
                        cv::FONT_HERSHEY_SIMPLEX,
                        0.75,
                        cv::Scalar(0, 255, 255, 255),
                        2,
                        cv::LINE_AA);
            overlap_ttl--;
        }

        // Push to display/output
        pl.InsertFrame(draw_frame.data);
        pl.ReleaseFrame(dump_res);

        // ============================================================
        // 9) PROD rotation by time -> /results then reset live EMPTY
        // ============================================================
        time_t now_t = ::time(nullptr);
        if (now_t > 0 && last_results_rotate > 0 &&
            (now_t - last_results_rotate) >= RESULTS_ROTATE_SECONDS)
        {
            rotate_live_to_results(live_ndjson, results_dir);
            last_results_rotate = now_t;
        }

        frame_idx++;
    }

    // ============================================================
    // END: finalize remaining finished_archive into finished_all + NDJSON
    // ============================================================
    {
        std::vector<int> finalize_ids;
        finalize_ids.reserve(8);

        for (const auto &kv : finished_archive_sec)
        {
            int id = kv.first;
            if (finished_all_sec.find(id) == finished_all_sec.end())
            {
                finished_all_sec[id] = kv.second;
                finalize_ids.push_back(id);
            }
        }

        emit_ndjson_for_new_confirmed(finalize_ids);
    }

    // Final rotate at exit (optional)
    rotate_live_to_results(live_ndjson, results_dir);

    std::cout << "[END] Finished(confirmed) pieces=" << (int)finished_all_sec.size() << std::endl;

    pl.Destroy();
}

void video_proc_realtime(char *argv[])
{
    // 调试级别
    int debug_mode = atoi(argv[13]);
    string video_path = argv[14];
    if (video_path == "realtime"){
        PipeLine pl(debug_mode);
        process_pipeline(argv, pl);
    }
    else{
        DisplayType display_type = (DISPLAY_MODE == 1) ? DISPLAY_LCD : DISPLAY_HDMI;
        VideoStreamPipeline pl(video_path, display_type, AI_FRAME_WIDTH, AI_FRAME_HEIGHT, 30, -1);
        process_pipeline(argv, pl);
    }
}

int main(int argc, char *argv[])
{
    cout << "case " << argv[0]
         << " built at " << __DATE__ << " " << __TIME__ << endl;

    if (argc != 15)
    {
        print_usage(argv[0]);
        return -1;
    }

    std::thread isp_thread(video_proc_realtime, argv);

    while (getchar() != 'q')
        usleep(10000);

    isp_stop.store(true);
    isp_thread.join();
    return 0;
}