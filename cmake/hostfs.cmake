# The microc hostfs toolchain (microc's `make hostfs`: build/hostfs/rootfs, the same as hostfs.tar): a STATIC ufsm for the container
# image, built by the image's own mcc against its C library (/usr/linux-x64) and its third-party libraries (/usr/linux-x64/ext:
# libcurl, zstd, blosc, zlib, libcrypto, jpeg) through its pkg-config, with its CUDA run time (/usr/cuda: libcudart.a = mcuda's mux,
# the GPU through NVIDIA's driver when libcuda.so.1 is there (dlopen), else the CPU). No glibc, no shared library: the binary runs in
# the image and on any x86-64 Linux. CMakePresets.json: --preset hostfs (build-hostfs/), hostfs-verify (build-hostfs-verify/).
#   UFSM_HOSTFS   the unpacked root file system (default: $ENV{UFSM_HOSTFS}, else ~/microc-main/build/hostfs/rootfs)
if(NOT UFSM_HOSTFS)
  if(DEFINED ENV{UFSM_HOSTFS})
    set(UFSM_HOSTFS $ENV{UFSM_HOSTFS})
  else()
    set(UFSM_HOSTFS $ENV{HOME}/microc-main/build/hostfs/rootfs)
  endif()
endif()
set(UFSM_HOSTFS ${UFSM_HOSTFS} CACHE PATH "microc hostfs rootfs (make hostfs: build/hostfs/rootfs, or hostfs.tar unpacked)")
if(NOT EXISTS ${UFSM_HOSTFS}/usr/mcc OR NOT EXISTS ${UFSM_HOSTFS}/usr/linux-x64/lib/libc.a OR NOT EXISTS ${UFSM_HOSTFS}/usr/cuda/lib64/libcudart.a)
  message(FATAL_ERROR "hostfs.cmake: no hostfs rootfs at ${UFSM_HOSTFS} (in microc: make hostfs; or -DUFSM_HOSTFS= / UFSM_HOSTFS=)")
endif()
set(UFSM_HOSTFS_BUILD ON CACHE BOOL "" FORCE)
set(UFSM_MCC ${UFSM_HOSTFS}/usr/mcc CACHE FILEPATH "the mcc binary" FORCE)
set(UFSM_MCC_CUDA ${UFSM_HOSTFS}/usr/cuda CACHE PATH "the CUDA run time (mcuda's mux)" FORCE)
set(PKG_CONFIG_EXECUTABLE ${UFSM_HOSTFS}/usr/bin/pkg-config CACHE FILEPATH "the image's pkg-config (its ext libraries)" FORCE)
include(${CMAKE_CURRENT_LIST_DIR}/mcc.cmake)
