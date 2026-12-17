import CoreGraphics
import Foundation
import Testing
@testable import FreefallCore

@Suite struct BarPositionTests {
    func freshDefaults() -> UserDefaults {
        let name = "ai.freefall.bar-position-tests.\(UUID().uuidString)"
        let d = UserDefaults(suiteName: name)!
        d.removePersistentDomain(forName: name)
        return d
    }

    private let mainVisible = CGRect(x: 0, y: 70, width: 1920, height: 985)
    private let externalVisible = CGRect(x: 1920, y: 0, width: 2560, height: 1415)
    private let barSize = CGSize(width: 340, height: 44)

    @Test func defaultsToCenteredUnderTheMenuBarWhenNothingIsSaved() {
        let d = freshDefaults()
        let o = BarPositionStore.origin(for: "display-main", size: barSize, visibleFrame: mainVisible, in: d)
        #expect(o == BarPositionStore.defaultOrigin(size: barSize, visibleFrame: mainVisible))
        #expect(CommandBox.fits(CGRect(origin: o, size: barSize), in: mainVisible))
    }

    @Test func draggedPositionPersistsAcrossLaunchesPerDisplay() {
        let d = freshDefaults()
        let mainSaved = BarPositionStore.save(CGPoint(x: 120, y: 240), size: barSize, displayID: "uuid-main",
                                              visibleFrame: mainVisible, to: d)
        let extSaved = BarPositionStore.save(CGPoint(x: 2400, y: 900), size: barSize, displayID: "uuid-ext",
                                             visibleFrame: externalVisible, to: d)
        #expect(mainSaved == CGPoint(x: 120, y: 240))
        #expect(extSaved == CGPoint(x: 2400, y: 900))

        // A fresh read (next launch) restores each display's own dragged position.
        #expect(BarPositionStore.origin(for: "uuid-main", size: barSize, visibleFrame: mainVisible, in: d)
            == CGPoint(x: 120, y: 240))
        #expect(BarPositionStore.origin(for: "uuid-ext", size: barSize, visibleFrame: externalVisible, in: d)
            == CGPoint(x: 2400, y: 900))
        // An unseen third display still uses its default position.
        let thirdVisible = CGRect(x: -1440, y: 0, width: 1440, height: 875)
        #expect(BarPositionStore.origin(for: "uuid-third", size: barSize, visibleFrame: thirdVisible, in: d)
            == BarPositionStore.defaultOrigin(size: barSize, visibleFrame: thirdVisible))
    }

    @Test func savedPositionIsClampedWhenTheDisplayShrinks() {
        let d = freshDefaults()
        _ = BarPositionStore.save(CGPoint(x: 1500, y: 950), size: barSize, displayID: "uuid-main",
                                  visibleFrame: mainVisible, to: d)
        let smaller = CGRect(x: 0, y: 60, width: 1280, height: 700)
        let restored = BarPositionStore.origin(for: "uuid-main", size: barSize, visibleFrame: smaller, in: d)
        let rect = CGRect(origin: restored, size: barSize)
        #expect(CommandBox.fits(rect, in: smaller))
        #expect(restored.x == smaller.maxX - barSize.width)
        #expect(restored.y == smaller.maxY - barSize.height)
    }

    @Test func displayKeyPrefersUUIDAndFallsBackToNumericID() {
        #expect(BarPositionStore.displayKey(uuid: "ABC-123", displayID: 1) == "ABC-123")
        #expect(BarPositionStore.displayKey(uuid: "  ", displayID: 42) == "display-42")
        #expect(BarPositionStore.displayKey(uuid: nil, displayID: 7) == "display-7")
    }

    @Test func displaySelectionUsesBarCenter() {
        let screens = [
            (key: "main", frame: CGRect(x: 0, y: 0, width: 1920, height: 1080), visible: mainVisible),
            (key: "ext", frame: CGRect(x: 1920, y: 0, width: 2560, height: 1440), visible: externalVisible),
        ]
        let onMain = CGRect(origin: CGPoint(x: 500, y: 400), size: barSize)
        let onExt = CGRect(origin: CGPoint(x: 2100, y: 600), size: barSize)
        #expect(BarPositionStore.display(for: onMain, screens: screens)?.key == "main")
        #expect(BarPositionStore.display(for: onExt, screens: screens)?.key == "ext")
    }

    @Test func layerShortcutsDefaultCleanlyAndRoundTrip() throws {
        let defaults = CompanionSettings()
        #expect(defaults.sendToBack == Shortcut.defaultSendToBack)
        #expect(defaults.bringToFront == Shortcut.defaultBringToFront)
        #expect(Shortcut.defaultSendToBack.display == "⌥⌘[")
        #expect(Shortcut.defaultBringToFront.display == "⌥⌘]")
        #expect(ShortcutRules.conflict(Shortcut.defaultSendToBack) == nil)
        #expect(ShortcutRules.conflict(Shortcut.defaultBringToFront) == nil)
        #expect(Shortcut.defaultSendToBack != Shortcut.defaultBringToFront)
        #expect(ShortcutRules.allowed(Shortcut.defaultSendToBack, others: [Shortcut.defaultTalk, Shortcut.defaultOpen, Shortcut.defaultBringToFront]))
        #expect(ShortcutRules.allowed(Shortcut.defaultBringToFront, others: [Shortcut.defaultTalk, Shortcut.defaultOpen, Shortcut.defaultSendToBack]))

        // Older saved settings without layer keys get the defaults.
        let old = try JSONDecoder().decode(CompanionSettings.self, from: Data(#"{"memoryEnabled":true}"#.utf8))
        #expect(old.sendToBack == Shortcut.defaultSendToBack)
        #expect(old.bringToFront == Shortcut.defaultBringToFront)

        // Explicit nil stays nil across save/load.
        var off = CompanionSettings()
        off.sendToBack = nil
        off.bringToFront = nil
        let back = try JSONDecoder().decode(CompanionSettings.self, from: JSONEncoder().encode(off))
        #expect(back.sendToBack == nil && back.bringToFront == nil)
    }
}
