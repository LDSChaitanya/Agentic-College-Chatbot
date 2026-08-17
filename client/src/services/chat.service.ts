import API from "./api";

// Client-side helper to send chat messages to the backend
// Backend response: { success: true, data: { message: "answer text" } }
// We return res.data.data so callers receive { message: "answer text" }
export const sendMessage = async (message: string) => {
  const res = await API.post("/chat/message", { message });
  return res.data.data;
};
