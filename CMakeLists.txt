cmake_minimum_required(VERSION 3.20)
project(pokechan C CXX)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE RelWithDebInfo)
endif()

add_subdirectory(gcn-recomp)
gcn_enable_languages()

gcn_add_game(
  NAME pokechan
  TITLE "Pokemon Channel"
  LABEL "Pokemon Channel Recomp"
  DISC_ID GPAE01
  DOL_SHA1 3523501ee45ea3d84e12096616cb05c1b9733c21
  SYMBOLS ${CMAKE_SOURCE_DIR}/analysis/symbols.txt
  TABLES ${CMAKE_SOURCE_DIR}/recomp
  FPS 60)

if(VITA AND TARGET game_recomp)
  include("$ENV{VITASDK}/share/vita.cmake" REQUIRED)

  set(VITA_RENDERER_SDK "$ENV{VITASDK}/arm-vita-eabi" CACHE PATH "Prefix containing libvitashark, libSceShaccCgExt, libmathneon (and optional libvitaGL)")
  option(POKECHAN_USE_VITAGXM "Build Playable Vita target using VitaGXM instead of vitaGL" ON)
  option(POKECHAN_DEV_TOOLS "Enable developer menu warps/cheats, telemetry logging, profiler, and remote *.req triggers" OFF)
  set(VITAGXM_SOURCE_DIR "${CMAKE_SOURCE_DIR}/../VitaGXM" CACHE PATH "Path to VitaGXM source tree")
  set(VITAINPUT_SOURCE_DIR "${CMAKE_SOURCE_DIR}/../VitaInput" CACHE PATH "Path to VitaInput source tree")
  set(POKECHAN_PGO "OFF" CACHE STRING "Vita PGO mode: OFF, GENERATE, or USE")

  target_sources(game_recomp PRIVATE ${CMAKE_SOURCE_DIR}/src/hle_gx.cpp ${CMAKE_SOURCE_DIR}/src/hle_hvqm4.cpp ${CMAKE_SOURCE_DIR}/src/hle_script.cpp ${CMAKE_SOURCE_DIR}/src/hle_pmini.cpp)
  foreach(_t game_recomp gcn_core pokechan_bench)
    if(TARGET ${_t})
      target_compile_options(${_t} PRIVATE -mcpu=cortex-a9 -mfpu=neon -mfloat-abi=hard -O3 -fno-math-errno -fno-trapping-math -fno-signed-zeros -ffunction-sections -fdata-sections)
    endif()
  endforeach()
  if(TARGET game_recomp)
    target_compile_options(game_recomp PRIVATE -fno-unwind-tables -fno-asynchronous-unwind-tables)
  endif()

  # Headless benchmark target
  target_link_options(pokechan_bench PRIVATE -pthread -Wl,-u,pthread_cancel)
  target_link_libraries(pokechan_bench PRIVATE
    SceRtc_stub
    ScePower_stub
    SceCtrl_stub
    SceTouch_stub
    SceAudio_stub
    SceSysmodule_stub
    m)
  vita_create_self(bench.self pokechan_bench UNSAFE)
  vita_create_vpk(pokechan_bench.vpk PKCH00001 bench.self
    VERSION 01.00
    NAME "Pokemon Channel Bench")

  # Playable Vita target (vitaGL default, or VitaGXM when POKECHAN_USE_VITAGXM=ON)
  add_subdirectory("${VITAINPUT_SOURCE_DIR}" "${CMAKE_BINARY_DIR}/vitainput")
  if(POKECHAN_USE_VITAGXM)
    set(VITAGXM_ENABLE_RUNTIME_CG ON CACHE BOOL "" FORCE)
    set(VITAGXM_VITASHARK_PREFIX "${VITA_RENDERER_SDK}" CACHE PATH "" FORCE)
    set(VITAGXM_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    add_subdirectory("${VITAGXM_SOURCE_DIR}" "${CMAKE_BINARY_DIR}/vitagxm")
    set(POKECHAN_RENDER_SRC src/render_vitagxm.cpp)
    set(POKECHAN_VPK_NAME pokechan.vpk)
    set(POKECHAN_TITLE_ID PKCH00001)
    set(POKECHAN_APP_NAME "Pokemon Channel")
  else()
    set(POKECHAN_RENDER_SRC src/render_vita.cpp)
    set(POKECHAN_VPK_NAME pokechan.vpk)
    set(POKECHAN_TITLE_ID PKCH00001)
    set(POKECHAN_APP_NAME "Pokemon Channel")
  endif()

  add_executable(pokechan_vita
    ${GCN_AUDIO_SOURCES}
    src/audio_vita.cpp
    src/vita_devmenu.cpp
    src/vita_glyphs.cpp
    ${POKECHAN_RENDER_SRC}
    src/vita_main.cpp)
  set_target_properties(pokechan_vita PROPERTIES C_STANDARD 11 CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON)
  target_include_directories(pokechan_vita PRIVATE
    ${GCN_RT}
    ${GCN_GEN_DIR}
    "${VITA_RENDERER_SDK}/include")
  target_compile_definitions(pokechan_vita PRIVATE ${GCN_GAME_DEFS})
  if(POKECHAN_DEV_TOOLS)
    target_compile_definitions(pokechan_vita PRIVATE POKECHAN_DEV_TOOLS=1)
    if(TARGET gcn_core)
      target_compile_definitions(gcn_core PRIVATE POKECHAN_DEV_TOOLS=1)
    endif()
  endif()
  target_compile_options(pokechan_vita PRIVATE
    -mcpu=cortex-a9 -mfpu=neon -mfloat-abi=hard -O3 -fno-math-errno
    -Wall -Wno-unused-function)
  target_link_options(pokechan_vita PRIVATE -pthread -Wl,-u,pthread_cancel
    "-Wl,-T,${CMAKE_SOURCE_DIR}/cmake/VitaMetadataGap.ld")
  set_property(TARGET pokechan_vita APPEND PROPERTY LINK_DEPENDS "${CMAKE_SOURCE_DIR}/cmake/VitaMetadataGap.ld")
  if(POKECHAN_USE_VITAGXM)
    target_link_options(pokechan_vita PRIVATE -Wl,--gc-sections)
    target_link_libraries(pokechan_vita PRIVATE
      gcn_core
      game_recomp
      -Wl,--start-group
        VitaGXM::VitaGXM
        VitaInput::VitaInput
        "${VITA_RENDERER_SDK}/lib/libmathneon.a"
        stdc++
        m
      -Wl,--end-group
      SceAppMgr_stub
      SceAppUtil_stub
      SceCommonDialog_stub
      SceRtc_stub
      ScePower_stub
      SceCtrl_stub
      SceTouch_stub
      SceAudio_stub)
  else()
    target_link_libraries(pokechan_vita PRIVATE
      gcn_core
      game_recomp
      -Wl,--start-group
        VitaInput::VitaInput
        "${VITA_RENDERER_SDK}/lib/libvitaGL.a"
        "${VITA_RENDERER_SDK}/lib/libvitashark.a"
        "${VITA_RENDERER_SDK}/lib/libSceShaccCgExt.a"
        "${VITA_RENDERER_SDK}/lib/libmathneon.a"
        stdc++
        m
      -Wl,--end-group
      taihen_stub
      SceShaccCg_stub
      SceKernelDmacMgr_stub
      SceGxm_stub
      SceDisplay_stub
      SceAppMgr_stub
      SceAppUtil_stub
      SceCommonDialog_stub
      SceSysmodule_stub
      SceRtc_stub
      ScePower_stub
      SceCtrl_stub
      SceTouch_stub
      SceAudio_stub)
  endif()
  if(NOT POKECHAN_PGO STREQUAL "OFF")
    include("${CMAKE_SOURCE_DIR}/cmake/VitaPGO.cmake")
  endif()
  vita_create_self(eboot.bin pokechan_vita UNSAFE)
  set(_vpk_extra_files)
  foreach(_art IN ITEMS icon0.png pic0.png livearea/contents/template.xml
          livearea/contents/startup.png livearea/contents/bg0.png)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/packaging/local_sce_sys/${_art}")
      list(APPEND _vpk_extra_files FILE "${CMAKE_CURRENT_SOURCE_DIR}/packaging/local_sce_sys/${_art}" "sce_sys/${_art}")
    elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/packaging/sce_sys/${_art}")
      list(APPEND _vpk_extra_files FILE "${CMAKE_CURRENT_SOURCE_DIR}/packaging/sce_sys/${_art}" "sce_sys/${_art}")
    endif()
  endforeach()
  file(GLOB _vpk_cached_shaders CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/packaging/vgxm_cache/*.gxp"
    "${CMAKE_CURRENT_SOURCE_DIR}/packaging/vgxm_cache/tev_keys.bin")
  foreach(_sh IN LISTS _vpk_cached_shaders)
    get_filename_component(_sh_name "${_sh}" NAME)
    list(APPEND _vpk_extra_files FILE "${_sh}" "vgxm_cache/${_sh_name}")
  endforeach()
  vita_create_vpk(${POKECHAN_VPK_NAME} ${POKECHAN_TITLE_ID} eboot.bin
    VERSION 01.02
    NAME "${POKECHAN_APP_NAME}"
    ${_vpk_extra_files})
endif()
