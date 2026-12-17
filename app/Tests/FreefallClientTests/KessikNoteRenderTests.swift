import CoreGraphics
import Foundation
import Testing
@testable import FreefallClient
@testable import FreefallCore

/// Kessik notes as the overlay really draws them (the panels' own view,
/// rendered offscreen): the owner's sequence below a stand-in video. Set
/// KESSIK_NOTE_SHOTS to a folder to keep the pictures.
@MainActor
@Suite struct KessikNoteRenderTests {
    static let size = CGSize(width: 900, height: 700)
    static let video = CGRect(x: 100, y: 60, width: 400, height: 225)

    func render(_ spec: DrawSpec) -> CGImage? {
        let anchor = CGPoint(x: 300, y: Self.video.maxY + 12)
        let item = DrawItem(spec: spec, place: DrawPlacement(rect: CGRect(origin: anchor, size: .zero), anchor: anchor), start: 0)
        return DrawShots.composite([item], over: Self.background(), size: Self.size, time: 3, scale: 1, reduceMotion: true)
    }

    static func background() -> CGImage? {
        let ctx = CGContext(data: nil, width: Int(size.width), height: Int(size.height), bitsPerComponent: 8, bytesPerRow: 0,
                            space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
        ctx.setFillColor(CGColor(gray: 0.97, alpha: 1))
        ctx.fill(CGRect(origin: .zero, size: size))
        ctx.setFillColor(CGColor(gray: 0.08, alpha: 1))
        // CG's origin is the bottom left.
        ctx.fill(CGRect(x: video.minX, y: size.height - video.maxY, width: video.width, height: video.height))
        return ctx.makeImage()
    }

    struct RGBA { let w: Int, h: Int, px: [UInt8] }

    static func pixels(_ img: CGImage) -> RGBA {
        let w = img.width, h = img.height
        var buf = [UInt8](repeating: 0, count: w * h * 4)
        let ctx = CGContext(data: &buf, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4,
                            space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
        ctx.draw(img, in: CGRect(x: 0, y: 0, width: w, height: h))
        return RGBA(w: w, h: h, px: buf)
    }

    /// The bounds and count of pixels near `rgb` (top-left origin).
    static func find(_ p: RGBA, _ rgb: UInt32, tol: Int = 48, fromY: Int = 0) -> (CGRect, Int) {
        let r = Int((rgb >> 16) & 0xFF), g = Int((rgb >> 8) & 0xFF), b = Int(rgb & 0xFF)
        var minX = Int.max, minY = Int.max, maxX = -1, maxY = -1, n = 0
        for y in fromY..<p.h {
            for x in 0..<p.w {
                let i = (y * p.w + x) * 4
                if abs(Int(p.px[i]) - r) <= tol && abs(Int(p.px[i + 1]) - g) <= tol && abs(Int(p.px[i + 2]) - b) <= tol {
                    n += 1
                    minX = min(minX, x); minY = min(minY, y); maxX = max(maxX, x); maxY = max(maxY, y)
                }
            }
        }
        return n == 0 ? (.null, 0) : (CGRect(x: minX, y: minY, width: maxX - minX + 1, height: maxY - minY + 1), n)
    }

    func keep(_ img: CGImage, _ name: String) {
        guard let dir = ProcessInfo.processInfo.environment["KESSIK_NOTE_SHOTS"] else { return }
        try? DrawShots.writePNG(img, to: URL(fileURLWithPath: dir).appendingPathComponent(name))
    }

    @Test func ownerSequenceRendersAsAsked() throws {
        let base = DrawSpec(shape: .card, nums: [300, 297], text: "Watch this part", id: "n1", keep: true)
        let plain = try #require(render(base))
        var red = base; red.color = "red"
        var larger = red; larger.size = 22
        var green = larger; green.bg = "green"
        let redImg = try #require(render(red)), largerImg = try #require(render(larger)), greenImg = try #require(render(green))
        keep(plain, "1-plain.png"); keep(redImg, "2-red.png"); keep(largerImg, "3-larger.png"); keep(greenImg, "4-green.png")

        // The text body: under the card's "Freefall" header, whose icon and the
        // left stripe take the accent colour (the default accent is orange-red).
        let body = Int(Self.video.maxY) + 38
        let (_, redPlain) = Self.find(Self.pixels(plain), 0xFF3B30, tol: 24, fromY: body)
        let (redBox, redCount) = Self.find(Self.pixels(redImg), 0xFF3B30, tol: 24, fromY: body)
        let (bigBox, bigCount) = Self.find(Self.pixels(largerImg), 0xFF3B30, tol: 24, fromY: body)
        #expect(redPlain < 60)  // only the stripe: the plain text is not red
        #expect(redCount > 100 && redBox.minY >= Self.video.maxY)  // red, below the video
        #expect(bigCount > redCount && bigBox.width * bigBox.height > redBox.width * redBox.height)  // larger
        let gp = Self.pixels(greenImg)
        let (fillBox, fillCount) = Self.find(gp, 0x34C759)
        #expect(fillCount > 5000 && fillBox.minY >= Self.video.maxY)  // a green fill below the video
        let (inkBox, _) = Self.find(gp, 0xFF3B30)
        #expect(fillBox.contains(CGPoint(x: inkBox.midX, y: inkBox.midY)))  // the red text sits on the fill
    }

    @Test func drawingStoreLayerChangeOnlyMovesThatSingleNote() throws {
        let store = DrawingStore()
        let place = DrawPlacement(rect: CGRect(x: 100, y: 100, width: 40, height: 40), anchor: CGPoint(x: 100, y: 100))
        let noteA = DrawItem(id: "note-a", spec: DrawSpec(shape: .card, nums: [100, 100], text: "A", id: "a", keep: true), place: place, start: 0)
        let noteB = DrawItem(id: "note-b", spec: DrawSpec(shape: .card, nums: [200, 200], text: "B", id: "b", keep: true), place: place, start: 0)
        let arrow = DrawItem(id: "arrow-1", spec: DrawSpec(shape: .arrow, nums: [10, 10, 80, 80], id: "arr"), place: place, start: 0)
        try store.add(noteA)
        try store.add(noteB)
        try store.add(arrow)

        // Default: everything is in front.
        #expect(store.isInFront(id: "note-a") && store.isInFront(id: "note-b") && store.isInFront(id: "arrow-1"))
        #expect(store.items(inFront: false).isEmpty)

        // Send only note A to the back.
        #expect(store.setLayer(id: "note-a", front: false))
        #expect(!store.isInFront(id: "note-a"))
        #expect(store.isInFront(id: "note-b"))
        #expect(store.isInFront(id: "arrow-1"))
        #expect(store.items(inFront: false).map(\.id) == ["note-a"])
        #expect(Set(store.items(inFront: true).map(\.id)) == ["note-b", "arrow-1"])

        // Bring note A back to the front.
        #expect(store.setLayer(id: "note-a", front: true))
        #expect(store.items(inFront: false).isEmpty)
        #expect(store.isInFront(id: "note-a"))
    }
}
