# What this fork adds to the launcher's build. The fork*.h and fork*.cpp files are picked up by the
# launcher's own source lists.

add_executable(launcher_configuration_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/LauncherConfigurationTests.cpp"
	include/configuration.h
	include/forkSettings.h
	include/forkSettingsPage.h
	src/configuration.cpp
	src/forkSettings.cpp
	src/forkSettingsLocation.cpp
	src/forkSettingsPage.cpp
)
target_link_libraries(launcher_configuration_tests Qt6::Widgets common kyty_test_gtest)
target_include_directories(launcher_configuration_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
# The page's test needs the offscreen platform plugin, which windeployqt leaves out.
target_compile_definitions(launcher_configuration_tests PRIVATE
	KYTY_QT_PLUGINS="${Qt6_DIR}/../../../plugins"
	KYTY_LAUNCHER_TEST_INI="${KYTY_TESTS_DIR}/data/launcher-v0.1.26.ini")
set_target_properties(launcher_configuration_tests PROPERTIES AUTOMOC ON)
if(BUILD_TESTING)
	add_test(NAME launcher_configuration COMMAND $<TARGET_FILE:launcher_configuration_tests>)
endif()

# Fork packages ship this marker instead of an empty Kyty.ini: the launcher then
# creates a portable Kyty.ini, and unpacking a newer package over an older one
# keeps it.
if(KYTY_BUILD_ORIGIN STREQUAL "Fork" AND NOT APPLE)
	install(FILES portable.txt DESTINATION .)
endif()
