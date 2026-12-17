import CoreGraphics
import Foundation

/// A saved origin for the floating Reach bar on one display (AppKit screen coordinates).
public struct BarPosition: Codable, Equatable, Sendable {
    public var x: Double
    public var y: Double

    public init(x: Double, y: Double) {
        self.x = x
        self.y = y
    }

    public init(_ point: CGPoint) {
        self.x = Double(point.x)
        self.y = Double(point.y)
    }

    public var point: CGPoint { CGPoint(x: x, y: y) }
}

/// Persists the Reach bar's dragged position across launches, independently per display.
/// Pure and unit-tested without creating real windows.
public enum BarPositionStore {
    public static let defaultsKey = "reachBarPositions"

    /// Stable identifier for a display: its persistent UUID when available,
    /// otherwise its numeric display id.
    public static func displayKey(uuid: String?, displayID: UInt32) -> String {
        if let uuid = uuid?.trimmingCharacters(in: .whitespacesAndNewlines), !uuid.isEmpty {
            return uuid
        }
        return "display-\(displayID)"
    }

    /// All saved bar positions keyed by display id.
    public static func load(from defaults: UserDefaults) -> [String: BarPosition] {
        guard let data = defaults.data(forKey: defaultsKey),
              let map = try? JSONDecoder().decode([String: BarPosition].self, from: data)
        else { return [:] }
        return map
    }

    /// Save a dragged origin for `displayID` (clamped inside `visibleFrame`)
    /// without disturbing positions saved for other displays.
    @discardableResult
    public static func save(_ origin: CGPoint, size: CGSize, displayID: String, visibleFrame: CGRect,
                            to defaults: UserDefaults) -> CGPoint {
        let clamped = CommandBox.clamped(CGRect(origin: origin, size: size), to: visibleFrame).origin
        var map = load(from: defaults)
        map[displayID] = BarPosition(clamped)
        if let data = try? JSONEncoder().encode(map) {
            defaults.set(data, forKey: defaultsKey)
        }
        return clamped
    }

    /// The bar's default origin on a display: centred horizontally, `gap` under
    /// the top of the visible frame, and always inside `visibleFrame`.
    public static func defaultOrigin(size: CGSize, visibleFrame: CGRect, gap: CGFloat = 12) -> CGPoint {
        CommandBox.floatingOrigin(size: size, visibleFrame: visibleFrame, gap: gap)
    }

    /// The bar's origin on `displayID`: its saved position clamped to the
    /// current `visibleFrame`, or the default position when none was saved.
    public static func origin(for displayID: String, size: CGSize, visibleFrame: CGRect,
                              in defaults: UserDefaults, gap: CGFloat = 12) -> CGPoint {
        if let saved = load(from: defaults)[displayID] {
            return CommandBox.clamped(CGRect(origin: saved.point, size: size), to: visibleFrame).origin
        }
        return defaultOrigin(size: size, visibleFrame: visibleFrame, gap: gap)
    }

    /// The display that owns `frame` (the one holding its centre, else the first).
    public static func display(for frame: CGRect,
                               screens: [(key: String, frame: CGRect, visible: CGRect)])
        -> (key: String, frame: CGRect, visible: CGRect)?
    {
        let c = CGPoint(x: frame.midX, y: frame.midY)
        return screens.first { s in
            s.frame.minX <= c.x && c.x <= s.frame.maxX && s.frame.minY <= c.y && c.y <= s.frame.maxY
        } ?? screens.first
    }
}
