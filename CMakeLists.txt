cmake_minimum_required(VERSION 3.20)
project(optiscaler_reflex2 VERSION 0.7.3 LANGUAGES CXX)

if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
    set(REFLEX2_TOP_LEVEL ON)
else()
    set(REFLEX2_TOP_LEVEL OFF)
endif()

option(REFLEX2_BUILD_TESTS "Build optiscaler-reflex2 unit tests" ${REFLEX2_TOP_LEVEL})
option(REFLEX2_BUILD_TOOLS "Build optiscaler-reflex2 diagnostic CLI tools" ON)
option(REFLEX2_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" OFF)

function(reflex2_apply_warnings target)
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4 /EHsc)
        if(REFLEX2_WARNINGS_AS_ERRORS)
            target_compile_options(${target} PRIVATE /WX)
        endif()
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra)
        if(REFLEX2_WARNINGS_AS_ERRORS)
            target_compile_options(${target} PRIVATE -Werror)
        endif()
    endif()
endfunction()

set(REFLEX2_SOURCES
    src/math.cpp
    src/camera_tracker.cpp
    src/fg_cadence.cpp
    src/temporal_hud.cpp
    src/mv_camera.cpp
    src/raw_input_win32.cpp
    src/latewarp_ngx_d3d12.cpp
)

if(WIN32)
    list(APPEND REFLEX2_SOURCES
        src/framewarp_engine.cpp
        src/framewarp_d3d12_resources.cpp
        src/framewarp_aux_passes.cpp
    )
endif()

add_library(reflex2 STATIC ${REFLEX2_SOURCES})
add_library(reflex2::reflex2 ALIAS reflex2)

find_package(Threads REQUIRED)
target_link_libraries(reflex2 PUBLIC Threads::Threads)
if(WIN32)
    target_link_libraries(reflex2 PUBLIC user32)
endif()

target_compile_features(reflex2 PUBLIC cxx_std_20)
set_target_properties(reflex2 PROPERTIES CXX_EXTENSIONS OFF)
target_include_directories(reflex2 PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
reflex2_apply_warnings(reflex2)

if(REFLEX2_BUILD_TESTS)
    enable_testing()

    function(reflex2_add_test name source)
        add_executable(${name} ${source})
        target_link_libraries(${name} PRIVATE reflex2)
        set_target_properties(${name} PROPERTIES CXX_EXTENSIONS OFF)
        reflex2_apply_warnings(${name})
        add_test(NAME ${name} COMMAND ${name})
    endfunction()

    reflex2_add_test(test_math tests/test_math.cpp)
    reflex2_add_test(test_camera_tracker tests/test_camera_tracker.cpp)
    reflex2_add_test(test_raw_input tests/test_raw_input.cpp)
    reflex2_add_test(test_profile_cache tests/test_profile_cache.cpp)
    reflex2_add_test(test_gamepad_input tests/test_gamepad_input.cpp)
    reflex2_add_test(test_fg_cadence tests/test_fg_cadence.cpp)
    reflex2_add_test(test_dlssg_queue tests/test_dlssg_queue.cpp)
    reflex2_add_test(test_temporal_hud tests/test_temporal_hud.cpp)
    reflex2_add_test(test_mv_camera tests/test_mv_camera.cpp)
    reflex2_add_test(test_draw_ahead tests/test_draw_ahead.cpp)
    reflex2_add_test(test_latewarp_ngx tests/test_latewarp_ngx.cpp)
    reflex2_add_test(test_late_latch tests/test_late_latch.cpp)
    reflex2_add_test(test_engine_policy tests/test_engine_policy.cpp)
    reflex2_add_test(test_shader_math tests/test_shader_math.cpp)
    reflex2_add_test(test_depth_prep_and_border tests/test_depth_prep_and_border.cpp)
    reflex2_add_test(test_fg_depth_and_hud tests/test_fg_depth_and_hud.cpp)

    find_package(Python3 COMPONENTS Interpreter)
    if(Python3_FOUND)
        add_test(
            NAME test_shader_bytecode_self_check
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/scripts/shader_bytecode.py self-check
                    --header-dir ${CMAKE_CURRENT_SOURCE_DIR}/include/reflex2
        )
    endif()
endif()

if(REFLEX2_BUILD_TOOLS)
    add_executable(reflex2_debug tools/reflex2_debug.cpp)
    target_link_libraries(reflex2_debug PRIVATE reflex2)
    set_target_properties(reflex2_debug PROPERTIES CXX_EXTENSIONS OFF)
    reflex2_apply_warnings(reflex2_debug)

    if(REFLEX2_BUILD_TESTS)
        add_executable(test_debug_tool tests/test_debug_tool.cpp)
        target_link_libraries(test_debug_tool PRIVATE reflex2)
        set_target_properties(test_debug_tool PROPERTIES CXX_EXTENSIONS OFF)
        reflex2_apply_warnings(test_debug_tool)
        target_compile_definitions(test_debug_tool PRIVATE
            REFLEX2_DEBUG_EXE_PATH="$<TARGET_FILE:reflex2_debug>"
            REFLEX2_REPO_ROOT_PATH="${CMAKE_CURRENT_SOURCE_DIR}"
        )
        add_test(NAME test_debug_tool COMMAND test_debug_tool $<TARGET_FILE:reflex2_debug> ${CMAKE_CURRENT_SOURCE_DIR})
    endif()
endif()
