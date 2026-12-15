import { Route, Routes } from "react-router-dom";
import { Sidebar } from "./components/Sidebar";
import { Library } from "./pages/Library";
import { Capture } from "./pages/Capture";
import { JobView } from "./pages/JobView";
import { Viewer } from "./pages/Viewer";
import { MultiCapture } from "./pages/MultiCapture";

export default function App() {
  return (
    <div className="app-shell">
      <Sidebar />
      <main>
        <Routes>
          <Route path="/" element={<Library />} />
          <Route path="/capture" element={<Capture />} />
          <Route path="/multicam" element={<MultiCapture />} />
          <Route path="/sessions/:id" element={<JobView />} />
          <Route path="/sessions/:id/view" element={<Viewer />} />
        </Routes>
      </main>
    </div>
  );
}
