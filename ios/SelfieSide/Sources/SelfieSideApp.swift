import SwiftUI

@main
struct SelfieSideApp: App {
    @State private var model = AppModel()

    var body: some Scene {
        WindowGroup { RootView().environment(model).preferredColorScheme(.dark) }
    }
}
