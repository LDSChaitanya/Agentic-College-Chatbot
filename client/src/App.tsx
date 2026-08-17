import { useState } from "react";
import { BrowserRouter, Routes, Route } from "react-router-dom";
import { Toaster } from "react-hot-toast";
import { MessageCircle } from "lucide-react";
import { AuthProvider } from "./context/AuthContext";
import HomePage from "./pages/HomePage";
import LoginPage from "./pages/LoginPage";
import SignupPage from "./pages/SignupPage";
import Navbar from "./components/Navbar";
import ChatDrawer from "./components/ChatDrawer";

const WithNavbar = ({ children }: { children: React.ReactNode }) => (
  <>
    <Navbar />
    {children}
  </>
);
export default function App() {
  const [chatOpen, setChatOpen] = useState(false);
  return (
    <AuthProvider>
      <BrowserRouter>
        <Toaster />
        <Routes>
          <Route
            path="/"
            element={
              <WithNavbar>
                <HomePage />
              </WithNavbar>
            }
          />
          <Route path="/login" element={<LoginPage />} />
          <Route path="/signup" element={<SignupPage />} />
        </Routes>
        {/* Chat drawer and floating button */}
        <ChatDrawer open={chatOpen} onClose={() => setChatOpen(false)} />
        <button
          onClick={() => setChatOpen(true)}
          aria-label="Open chat"
          className="fixed bottom-6 right-6 z-50 w-14 h-14 bg-maroon text-white rounded-full flex items-center justify-center shadow-xl hover:bg-maroon-dark transition-colors"
        >
          <MessageCircle className="w-6 h-6" />
        </button>
      </BrowserRouter>
    </AuthProvider>
  );
}