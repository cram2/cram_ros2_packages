cmake_minimum_required(VERSION 3.8)
project(robokudo_models NONE)

find_package(ament_cmake REQUIRED)

install(DIRECTORY data weights DESTINATION share/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(test_models test/test_models.py)
endif()

ament_package()
