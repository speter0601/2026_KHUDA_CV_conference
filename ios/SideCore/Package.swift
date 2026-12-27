// swift-tools-version: 5.10
import PackageDescription

let package = Package(
    name: "SideCore",
    platforms: [.iOS(.v17), .macOS(.v14)],
    products: [.library(name: "SideCore", targets: ["SideCore"])],
    targets: [
        .target(name: "SideCore", resources: [.process("Resources")]),
        .testTarget(name: "SideCoreTests", dependencies: ["SideCore"], resources: [.copy("Fixtures")]),
    ]
)
