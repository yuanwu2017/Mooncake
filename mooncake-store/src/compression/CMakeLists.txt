option(STORE_USE_COMPRESSION "Enable host object compression" OFF)
option(STORE_USE_QAT "Enable Intel qatlib for host object compression" OFF)
option(STORE_USE_NVCOMP "Enable trusted MCKD GPU decompression" OFF)
if(NOT
   (STORE_USE_COMPRESSION
    OR STORE_USE_QAT
    OR STORE_USE_NVCOMP))
  return()
endif()

find_package(ZLIB REQUIRED)
add_library(mooncake_compression STATIC block_codec.cpp)
set_target_properties(mooncake_compression PROPERTIES POSITION_INDEPENDENT_CODE
                                                      ON)
target_include_directories(mooncake_compression
                           PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/../../include)
target_link_libraries(
  mooncake_compression
  PUBLIC yalantinglibs::yalantinglibs cachelib_memory_allocator
  PRIVATE ZLIB::ZLIB)
if(STORE_USE_NVCOMP)
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  find_package(nvcomp 6.1 CONFIG REQUIRED)
  target_sources(mooncake_compression PRIVATE gpu_codec.cpp gpu_copy.cu)
  set_target_properties(mooncake_compression PROPERTIES CUDA_RUNTIME_LIBRARY
                                                        Shared)
  target_link_libraries(
    mooncake_compression PRIVATE mooncake_common CUDA::cudart CUDA::cuda_driver
                                 nvcomp::nvcomp)
endif()
if(BUILD_UNIT_TESTS)
  add_executable(store_kv_codec_test
                 ../../tests/compression/block_codec_test.cpp)
  target_link_libraries(store_kv_codec_test PRIVATE mooncake_compression
                                                    ZLIB::ZLIB)
  add_test(NAME store_kv_codec_test COMMAND store_kv_codec_test)
  if(STORE_USE_NVCOMP)
    add_executable(store_gpu_codec_test
                   ../../tests/compression/gpu_codec_test.cpp)
    target_link_libraries(
      store_gpu_codec_test PRIVATE mooncake_compression mooncake_common
                                   CUDA::cudart)
    add_test(NAME store_gpu_codec_test COMMAND store_gpu_codec_test)
    set_tests_properties(store_gpu_codec_test PROPERTIES SKIP_RETURN_CODE 77)
  endif()
endif()
if(STORE_USE_QAT)
  find_path(QAT_INCLUDE_DIR cpa.h PATH_SUFFIXES qat REQUIRED)
  find_path(
    QAT_DC_INCLUDE_DIR cpa_dc.h
    HINTS ${QAT_INCLUDE_DIR}
    PATH_SUFFIXES dc REQUIRED)
  find_library(QAT_LIBRARY NAMES qat qat_s REQUIRED)
  find_library(QAT_USDM_LIBRARY NAMES usdm usdm_drv_s REQUIRED)
  target_sources(mooncake_compression PRIVATE qat.cpp)
  target_compile_definitions(mooncake_compression PRIVATE MOONCAKE_STORE_QAT)
  target_include_directories(mooncake_compression PRIVATE ${QAT_INCLUDE_DIR}
                                                          ${QAT_DC_INCLUDE_DIR})
  target_link_libraries(mooncake_compression PRIVATE ${QAT_LIBRARY}
                                                     ${QAT_USDM_LIBRARY})
endif()
