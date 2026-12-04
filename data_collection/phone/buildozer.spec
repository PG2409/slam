[app]
title = OnePlus Visual Inertial Recorder
package.name = wifisensorstreamer
package.domain = org.harsh.autonomous
source.dir = .
source.include_exts = py
version = 0.3.0
requirements = python3,kivy,pyjnius
orientation = portrait
fullscreen = 0
android.permissions = INTERNET,CAMERA
android.api = 36
android.minapi = 26
android.ndk = 29
android.archs = arm64-v8a
android.accept_sdk_license = False
p4a.branch = develop

[buildozer]
log_level = 2
warn_on_root = 1
