include_directories(${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_BINARY_DIR})

# server-context containing the core server logic, used by llama-server and CLI

set(TARGET server-context)

add_library(${TARGET} STATIC
    server-chat.cpp
    server-chat.h
    server-task.cpp
    server-task.h
    server-queue.cpp
    server-queue.h
    server-common.cpp
    server-common.h
    server-decision.cpp
    server-decision.h
    server-context.cpp
    server-context.h
    server-realtime.cpp
    server-realtime.h
    server-stream.cpp
    server-stream.h
    server-tools.cpp
    server-tools.h
    server-mcp.cpp
    server-mcp.h
    server-schema.cpp
    server-schema.h
    server-slot-sched.cpp
    server-slot-sched.h
)

if (BUILD_SHARED_LIBS)
    set_target_properties(${TARGET} PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()

target_include_directories(${TARGET} PRIVATE ../mtmd)
target_include_directories(${TARGET} PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(${TARGET} PUBLIC llama-common mtmd ${CMAKE_THREAD_LIBS_INIT})
target_link_libraries(${TARGET} PRIVATE vendor::hash)

# fork: sources kept apart from the upstream list above
target_sources(${TARGET} PRIVATE
    fork/server-context-fork.cpp
    fork/server-context-fork.h
    fork/server-task-fork.cpp
    fork/server-task-fork.h
    fork/server-role-fork.cpp
    fork/server-role-fork.h
    fork/loop-detector-fork.cpp
    fork/loop-detector-fork.h
    fork/prewarm-shapes-fork.cpp
    fork/prewarm-shapes-fork.h
)

# llama-server-impl: server logic, reusable by app

set(TARGET llama-server-impl)

add_library(${TARGET}
    server.cpp
    server-connect.cpp
    server-connect.h
    server-http.cpp
    server-http.h
    server-models.cpp
    server-models.h
    server-models-sched.cpp
    server-models-sched.h
    server-service.cpp
    server-service.h
)
set_target_properties(${TARGET} PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)

target_include_directories(${TARGET} PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_include_directories(${TARGET} PRIVATE ../mtmd ${PROJECT_SOURCE_DIR})
target_link_libraries(${TARGET} PUBLIC server-context llama-ui cpp-httplib ${CMAKE_THREAD_LIBS_INIT})

add_dependencies(${TARGET} llama-ui-assets)

if(LLAMA_TOOLS_INSTALL)
    install(TARGETS ${TARGET} LIBRARY)
endif()

# fork: sources kept apart from the upstream list above
target_sources(${TARGET} PRIVATE
    fork/server-models-fork.cpp
    fork/server-models-fork.h
    fork/server-gpu-sensors-fork.cpp
    fork/server-pool-fork.cpp
    fork/server-pool-fork.h
    fork/server-pool-ui-fork.inc
    fork/server-trace-fork.cpp
    fork/server-trace-fork.h
)
# fork: the pool discovery, the hash of the key a router proves and the network interfaces it broadcasts on
target_link_libraries(${TARGET} PRIVATE vendor::hash)
if (WIN32)
    target_link_libraries(${TARGET} PRIVATE iphlpapi)
endif()

# llama-server executable

set(TARGET llama-server)

add_executable(${TARGET} main.cpp)
install(TARGETS ${TARGET} RUNTIME)

target_link_libraries(${TARGET} PRIVATE llama-server-impl)
target_compile_features(${TARGET} PRIVATE cxx_std_17)
