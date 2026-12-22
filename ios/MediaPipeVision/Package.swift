// swift-tools-version: 5.10
// MediaPipe 1.5.0 의 얼굴 인식 부분만 받는 얇은 포장.
// 공식 패키지(github.com/google-ai-edge/mediapipe)를 그대로 넣으면 저장소 전체(수 GB)를 받아야 해서,
// 공식 Package.swift 에 적힌 같은 파일과 체크섬만 가져온다.
import PackageDescription

let base = "https://dl.google.com/cpdc/20261217-205727"

let package = Package(
    name: "MediaPipeVision",
    platforms: [.iOS(.v17)],
    products: [
        .library(name: "MediaPipeVision", targets: [
            "MediaPipeTasksVision", "MediaPipeTasksCommonBinary", "MediaPipeTasksRuntime",
            "MediaPipeTasksGpuRuntime", "MediaPipeTasksGraphRuntime", "MediaPipeLinker",
        ]),
    ],
    targets: [
        .binaryTarget(name: "MediaPipeTasksVision", url: "\(base)/MediaPipeTasksVision-1.5.0.xcframework.zip",
                      checksum: "30b5324bacd2a6eeaf5c60ff48450810f6986e31f3ba1f007ee946cd1d8ed396"),
        .binaryTarget(name: "MediaPipeTasksCommonBinary", url: "\(base)/MediaPipeTasksCommon-1.5.0.xcframework.zip",
                      checksum: "e278678352d660429ffac8b5dd9d3bccb0cbef85cf14b279975a369f8bd264e5"),
        .binaryTarget(name: "MediaPipeTasksRuntime", url: "\(base)/MediaPipeTasksRuntime-1.5.0.xcframework.zip",
                      checksum: "760ee9162e2952036d58a47f4b0eef55d43024f5641658994ad3af8f3ce10ddf"),
        .binaryTarget(name: "MediaPipeTasksGpuRuntime", url: "\(base)/MediaPipeTasksGpuRuntime-1.5.0.xcframework.zip",
                      checksum: "4e6adb73d4906aca5d6a6ddb711699d594b4502f5bcffb260138294f9d68386e"),
        .binaryTarget(name: "MediaPipeTasksGraphRuntime", url: "\(base)/MediaPipeTasksGraphRuntime-1.5.0.xcframework.zip",
                      checksum: "3c33dd9ae200e61ec8d0a93e91ecf46fabc9fe5361e0b32b9f177d3fae15fb06"),
        .target(name: "MediaPipeLinker"),
    ]
)
