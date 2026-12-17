import AppKit
import CoreGraphics
import FreefallClient
import FreefallCore
import SwiftUI

/// Compact floating Reach bar: push-to-talk mic, request field, and Stop pill.
/// Drag anywhere on the bar background to move it; its position is remembered
/// per display across launches.
struct ReachBarView: View {
    @ObservedObject var state: AppState
    @FocusState private var fieldFocused: Bool
    var onFocusRequest: ((Bool) -> Void)?

    private var isActive: Bool {
        state.menuBarActivity.isActive || state.current != nil
    }

    var body: some View {
        HStack(spacing: 8) {
            Button { state.listening ? state.stopListening() : state.startListening() } label: {
                ZStack {
                    Circle().fill(state.listening ? P.canopy : Color.clear)
                    Circle().stroke(state.listening ? Color.clear : P.canopy, lineWidth: 1.2)
                    Image(systemName: "mic.fill").font(.system(size: 11, weight: .semibold))
                        .foregroundStyle(state.listening ? .white : P.canopy)
                }
                .frame(width: 26, height: 26)
            }
            .buttonStyle(.plain)
            .accessibilityLabel(state.listening ? "Stop listening" : "Talk")
            .help("Talk: hold \(state.companion.talk.display)")

            TextField("Ask Reach to do something", text: $state.draft)
                .textFieldStyle(.plain)
                .font(T.body)
                .foregroundStyle(P.ink)
                .focused($fieldFocused)
                .onSubmit { state.ask(state.draft) }
                .frame(minWidth: 200, maxWidth: 260)

            Button { state.stop() } label: {
                HStack(spacing: 5) {
                    RoundedRectangle(cornerRadius: 1.5)
                        .fill(isActive ? Color.white : P.cutaway)
                        .frame(width: 7, height: 7)
                    Text("Stop")
                        .font(T.label)
                        .foregroundStyle(isActive ? Color.white : P.ink)
                }
                .padding(.horizontal, 10)
                .frame(height: 26)
                .background(Capsule().fill(isActive ? P.cutaway : P.surfaceSunken))
                .overlay(Capsule().stroke(isActive ? Color.clear : P.hairlineStrong, lineWidth: 0.5))
                .contentShape(Capsule())
            }
            .buttonStyle(.plain)
            .accessibilityLabel("Stop")
            .help("Stop Reach (Esc twice)")
        }
        .padding(.leading, 8)
        .padding(.trailing, 8)
        .frame(height: 44)
        .floatingSurface(Capsule(), material: .regularMaterial)
        .fixedSize()
        .onReceive(NotificationCenter.default.publisher(for: ReachBarController.focusFieldNotification)) { _ in
            fieldFocused = true
            onFocusRequest?(true)
        }
    }
}

/// Borderless, draggable floating panel for the Reach bar.
final class ReachBarPanel: NSPanel {
    init(contentViewController: NSViewController) {
        super.init(
            contentRect: NSRect(origin: .zero, size: contentViewController.preferredContentSize),
            styleMask: [.borderless, .nonactivatingPanel],
            backing: .buffered,
            defer: false
        )
        self.contentViewController = contentViewController
        level = .floating
        isOpaque = false
        backgroundColor = .clear
        hasShadow = false
        hidesOnDeactivate = false
        isReleasedWhenClosed = false
        isMovable = true
        isMovableByWindowBackground = true
        collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
        sharingType = .none
        setAccessibilityLabel("Reach bar")
    }

    override var canBecomeKey: Bool { true }
    override var canBecomeMain: Bool { false }
}

/// Owns the Reach bar panel, remembers its dragged position per display across
/// launches, and updates its window level (in front by default).
final class ReachBarController {
    static let focusFieldNotification = Notification.Name("FreefallReachBarFocusField")
    static let frontLevel: NSWindow.Level = .floating
    static let backLevel: NSWindow.Level = .normal

    let state: AppState
    let defaults: UserDefaults
    private(set) var panel: ReachBarPanel?
    private(set) var inFront = true
    private var moveObserver: NSObjectProtocol?
    private var screenObserver: NSObjectProtocol?
    private var placing = false

    init(state: AppState, defaults: UserDefaults? = nil) {
        self.state = state
        self.defaults = defaults ?? state.defaults
    }

    deinit {
        if let moveObserver { NotificationCenter.default.removeObserver(moveObserver) }
        if let screenObserver { NotificationCenter.default.removeObserver(screenObserver) }
    }

    /// Stable display key for an NSScreen (persistent display UUID, else numeric id).
    static func displayKey(for screen: NSScreen) -> String {
        let id = (screen.deviceDescription[NSDeviceDescriptionKey("NSScreenNumber")] as? NSNumber)?.uint32Value
            ?? CGMainDisplayID()
        let uuid: String? = CGDisplayCreateUUIDFromDisplayID(id).map { ref in
            CFUUIDCreateString(nil, ref.takeRetainedValue()) as String
        }
        return BarPositionStore.displayKey(uuid: uuid, displayID: id)
    }

    /// Creates the bar panel without ordering it on screen (also used by tests).
    func makePanel() -> ReachBarPanel {
        if let panel { return panel }
        let host = NSHostingController(rootView: ReachBarView(state: state))
        host.sizingOptions = [.preferredContentSize]
        host.view.setFrameSize(host.preferredContentSize)
        let p = ReachBarPanel(contentViewController: host)
        p.sharingType = state.letModelSeeFreefall ? .readOnly : .none
        p.level = inFront ? Self.frontLevel : Self.backLevel
        moveObserver = NotificationCenter.default.addObserver(
            forName: NSWindow.didMoveNotification, object: p, queue: .main
        ) { [weak self] _ in
            MainActor.assumeIsolated { self?.handleMove() }
        }
        if screenObserver == nil {
            screenObserver = NotificationCenter.default.addObserver(
                forName: NSApplication.didChangeScreenParametersNotification, object: nil, queue: .main
            ) { [weak self] _ in
                MainActor.assumeIsolated { self?.repositionForCurrentScreen() }
            }
        }
        panel = p
        return p
    }

    /// Place the bar at its remembered origin on the given display (without ordering it on screen).
    @discardableResult
    func place(displayKey: String, visibleFrame: CGRect) -> CGPoint {
        let p = makePanel()
        let size = p.frame.size
        let origin = BarPositionStore.origin(for: displayKey, size: size, visibleFrame: visibleFrame, in: defaults)
        placing = true
        p.setFrameOrigin(origin)
        placing = false
        return origin
    }

    /// Record a dragged position against the display that holds the bar's centre.
    @discardableResult
    func recordMove(frame: CGRect, screens: [(key: String, frame: CGRect, visible: CGRect)]) -> (key: String, origin: CGPoint)? {
        guard let target = BarPositionStore.display(for: frame, screens: screens) else { return nil }
        let saved = BarPositionStore.save(frame.origin, size: frame.size, displayID: target.key,
                                          visibleFrame: target.visible, to: defaults)
        return (target.key, saved)
    }

    func show(on screen: NSScreen? = nil, focus: Bool = false) {
        let p = makePanel()
        let target = screen ?? screenAtPointer() ?? NSScreen.main
        if let target {
            place(displayKey: Self.displayKey(for: target), visibleFrame: target.visibleFrame)
        }
        p.sharingType = state.letModelSeeFreefall ? .readOnly : .none
        if focus {
            NSApp.activate(ignoringOtherApps: true)
            p.level = Self.frontLevel
            p.makeKeyAndOrderFront(nil)
            NotificationCenter.default.post(name: Self.focusFieldNotification, object: nil)
        } else if inFront {
            p.level = Self.frontLevel
            p.orderFrontRegardless()
        } else {
            p.level = Self.backLevel
            p.orderBack(nil)
        }
    }

    /// Bring the bar to the front (raising Stop and the request field above
    /// other windows even if the bar was previously sent to the back).
    func summon(on screen: NSScreen? = nil) {
        inFront = true
        show(on: screen, focus: true)
    }

    /// Offscreen state transition for summoning the bar without ordering it on screen (tests).
    @discardableResult
    func prepareSummon() -> ReachBarPanel {
        inFront = true
        let p = makePanel()
        p.level = Self.frontLevel
        return p
    }

    func setLayer(front: Bool) {
        inFront = front
        guard let p = panel else { return }
        p.level = front ? Self.frontLevel : Self.backLevel
        if p.isVisible {
            if front { p.orderFrontRegardless() } else { p.orderBack(nil) }
        }
    }

    func setVisibleToCapture(_ on: Bool) {
        panel?.sharingType = on ? .readOnly : .none
    }

    private func screenAtPointer() -> NSScreen? {
        let screens = NSScreen.screens
        let visible = CommandBox.visibleFrame(at: NSEvent.mouseLocation, screens: screens.map { ($0.frame, $0.visibleFrame) })
        return screens.first { $0.visibleFrame == visible } ?? NSScreen.main
    }

    private func handleMove() {
        guard !placing, let p = panel else { return }
        let screens = NSScreen.screens.map { (key: Self.displayKey(for: $0), frame: $0.frame, visible: $0.visibleFrame) }
        guard let saved = recordMove(frame: p.frame, screens: screens) else { return }
        if saved.origin != p.frame.origin {
            placing = true
            p.setFrameOrigin(saved.origin)
            placing = false
        }
    }

    private func repositionForCurrentScreen() {
        guard let p = panel, let screen = p.screen ?? NSScreen.main else { return }
        place(displayKey: Self.displayKey(for: screen), visibleFrame: screen.visibleFrame)
    }
}
