cmake_minimum_required(VERSION 3.20)
project(AgentsSDKPackageConsumer LANGUAGES CXX)

find_package(AgentsSDK CONFIG REQUIRED)
add_executable(agents_sdk_package_consumer main.cpp)
target_link_libraries(agents_sdk_package_consumer PRIVATE AgentsSDK::AgentsSDK)
