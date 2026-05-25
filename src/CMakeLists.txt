set(botsort_dir "${CMAKE_CURRENT_SOURCE_DIR}/../botsort")
include_directories(${botsort_dir})

file(GLOB botsort_files_src
    "${botsort_dir}/*.cpp"
)


set(video_stream_pipeline_dir "${CMAKE_CURRENT_SOURCE_DIR}/video_stream_pipeline")
include_directories(${video_stream_pipeline_dir}/include)
include_directories(${video_stream_pipeline_dir}/video_source)
include_directories(${video_stream_pipeline_dir})

file(GLOB video_stream_pipeline_files_src
    "${video_stream_pipeline_dir}/*.cc"
    "${video_stream_pipeline_dir}/video_source/*.cc"
)

set(src main.cc ai_base.cc ai_utils.cc video_pipeline.cc yolov8_det.cc feature.cc ${botsort_files_src} ${video_stream_pipeline_files_src} )
set(bin botsort_track.elf)

include_directories(${PROJECT_SOURCE_DIR})
include_directories(${nncase_sdk_root}/riscv64/rvvlib/include)
include_directories(${k230_mpp_root}/userapps/api/)
include_directories(${k230_mpp_root}/include)
include_directories(${k230_mpp_root}/include/comm)
include_directories(${k230_mpp_root}/userapps/sample/sample_vo)
include_directories(${k230_mpp_root}/middleware/src/mp4_format/include)
include_directories(${k230_mpp_root}/middleware/src/ffmpeg/src)
link_directories(${nncase_sdk_root}/riscv64/rvvlib/)
link_directories(${k230_sdk_build}/rtsmart/mpp/middleware/lib)
include_directories(../botsort)
include_directories(../../libs/Eigen32)

add_executable(${bin} ${src})
target_link_libraries(${bin} -Wl,--start-group rvv Nncase.Runtime.Native nncase.rt_modules.k230 functional_k230 sys vicap vb isp vo mp4_format avformat avcodec avutil x264 vdec venc uvc connector sensor atomic gsdma -Wl,--end-group)

target_link_libraries(${bin} opencv_imgcodecs opencv_imgproc opencv_core zlib libjpeg-turbo libopenjp2 libpng libtiff libwebp csi_cv)

install(TARGETS ${bin} DESTINATION bin)

add_compile_options(-ffunction-sections -fdata-sections)

add_link_options(-Wl,--gc-sections)