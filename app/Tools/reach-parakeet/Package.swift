// swift-tools-version: 6.0
// Reach's on-device speech model: Parakeet TDT 0.6B v3 (Core ML) through FluidAudio.
// A separate package so the app's own build and tests do not fetch it.
//   swift build -c release   ->   .build/release/reach-parakeet
import PackageDescription

let package = Package(
    name: "reach-parakeet",
    platforms: [.macOS(.v14)],
    dependencies: [.package(url: "https://github.com/FluidInference/FluidAudio.git", from: "0.12.4")],
    targets: [
        .executableTarget(
            name: "reach-parakeet",
            dependencies: [.product(name: "FluidAudio", package: "FluidAudio")],
            swiftSettings: [.swiftLanguageMode(.v5)]
        )
    ]
)
