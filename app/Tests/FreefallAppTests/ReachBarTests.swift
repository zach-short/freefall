import AppKit
import Foundation
import FreefallCore
import Testing
@testable import FreefallApp

@MainActor
@Suite struct ReachBarTests {
    func freshDefaults() -> (UserDefaults, String) {
        let name = "ai.freefall.reach-bar-tests.\(UUID().uuidString)"
        let d = UserDefaults(suiteName: name)!
        d.removePersistentDomain(forName: name)
        return (d, name)
    }

    @Test func barIsDraggableAndRemembersItsPositionPerDisplayAcrossLaunches() {
        _ = NSApplication.shared
        let (store, suite) = freshDefaults()
        defer { store.removePersistentDomain(forName: suite) }

        let mainFrame = CGRect(x: 0, y: 0, width: 1920, height: 1080)
        let mainVisible = CGRect(x: 0, y: 70, width: 1920, height: 985)
        let extFrame = CGRect(x: 1920, y: 0, width: 2560, height: 1440)
        let extVisible = CGRect(x: 1920, y: 0, width: 2560, height: 1415)
        let screens = [
            (key: "disp-main", frame: mainFrame, visible: mainVisible),
            (key: "disp-ext", frame: extFrame, visible: extVisible),
        ]

        // First launch: bar is movable by its background and starts at default origin.
        let state1 = AppState(store: store)
        let bar1 = ReachBarController(state: state1, defaults: store)
        let panel1 = bar1.makePanel()
        defer { panel1.orderOut(nil) }
        #expect(panel1.isMovable)
        #expect(panel1.isMovableByWindowBackground)
        #expect(panel1.level == ReachBarController.frontLevel)
        #expect(bar1.inFront)

        let startOrigin = bar1.place(displayKey: "disp-main", visibleFrame: mainVisible)
        #expect(startOrigin == BarPositionStore.defaultOrigin(size: panel1.frame.size, visibleFrame: mainVisible))

        // Drag on main display and on external display.
        let draggedMain = CGPoint(x: 140, y: 310)
        let savedMain = bar1.recordMove(frame: CGRect(origin: draggedMain, size: panel1.frame.size), screens: screens)
        #expect(savedMain?.key == "disp-main" && savedMain?.origin == draggedMain)

        let draggedExt = CGPoint(x: 2350, y: 820)
        let savedExt = bar1.recordMove(frame: CGRect(origin: draggedExt, size: panel1.frame.size), screens: screens)
        #expect(savedExt?.key == "disp-ext" && savedExt?.origin == draggedExt)

        // Second launch (fresh AppState & ReachBarController reading the same UserDefaults).
        let state2 = AppState(store: store)
        let bar2 = ReachBarController(state: state2, defaults: store)
        let panel2 = bar2.makePanel()
        defer { panel2.orderOut(nil) }
        #expect(bar2.place(displayKey: "disp-main", visibleFrame: mainVisible) == draggedMain)
        #expect(bar2.place(displayKey: "disp-ext", visibleFrame: extVisible) == draggedExt)
    }

    @Test func layerDefaultsInFrontSendsBackBringsFrontAndSummonAlwaysReachesStop() {
        _ = NSApplication.shared
        let (store, suite) = freshDefaults()
        defer { store.removePersistentDomain(forName: suite) }

        let state = AppState(store: store)
        let bar = ReachBarController(state: state, defaults: store)
        let panel = bar.makePanel()
        defer { panel.orderOut(nil) }

        // Default is in front.
        #expect(bar.inFront)
        #expect(panel.level == ReachBarController.frontLevel)
        #expect(state.overlay.front)

        // Send notes and bar to the back.
        state.overlay.setLayer(front: false)
        bar.setLayer(front: false)
        #expect(!bar.inFront)
        #expect(panel.level == ReachBarController.backLevel)
        #expect(!state.overlay.front)

        // Summon while behind other windows: brings bar (with Stop pill) and overlay back to front.
        state.overlay.setLayer(front: true)
        let summoned = bar.prepareSummon()
        #expect(bar.inFront)
        #expect(summoned.level == ReachBarController.frontLevel)
        #expect(state.overlay.front)

        // Send back again, then bring explicitly to front.
        bar.setLayer(front: false)
        state.overlay.setLayer(front: false)
        #expect(!bar.inFront && panel.level == ReachBarController.backLevel)
        bar.setLayer(front: true)
        state.overlay.setLayer(front: true)
        #expect(bar.inFront && panel.level == ReachBarController.frontLevel && state.overlay.front)
    }
}
