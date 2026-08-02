const showResult = (elementId, content, isError = false) => {
  const element = document.getElementById(elementId);
  element.className = `result ${isError ? "error" : ""}`;
  element.textContent = content;
};

const requestJson = async (url, options) => {
  const apiKey = document.getElementById("api-key")?.value.trim();
  const headers = new Headers(options?.headers || {});
  if (apiKey) headers.set("X-API-Key", apiKey);
  const requestOptions = { ...options, headers };
  const response = await fetch(url, requestOptions);
  const body = await response.json();
  if (!response.ok) throw new Error(body.error || "Request failed.");
  return body;
};

const refreshStats = async () => {
  try {
    const stats = await requestJson("/dashboard/stats");
    document.getElementById("visits").textContent = stats.total_store_visits;
    document.getElementById("recognized").textContent = stats.recognized_customer_visits;
    document.getElementById("positive-rate").textContent = `${stats.positive_feedback_rate}%`;
    document.getElementById("chats").textContent = stats.chat_messages;
  } catch (_) {
    // The dashboard actions remain usable even if initial statistics cannot load.
  }
};

document.getElementById("chat-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const message = document.getElementById("chat-message").value;
  try {
    const result = await requestJson("/chatbot", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message }),
    });
    showResult("chat-result", `${result.bot_reply}\n\nIntent: ${result.intent} (${result.matched_by}, ${Math.round(result.intent_confidence * 100)}%)`);
    refreshStats();
  } catch (error) {
    showResult("chat-result", error.message, true);
  }
});

document.getElementById("sentiment-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const text = document.getElementById("review-text").value;
  try {
    const result = await requestJson("/analyze-sentiment", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
    showResult("sentiment-result", `${result.predicted_sentiment} sentiment (${Math.round(result.confidence * 100)}% confidence)`);
    refreshStats();
  } catch (error) {
    showResult("sentiment-result", error.message, true);
  }
});

const setupImageForm = (formId, fileId, endpoint, resultId, formatter) => {
  document.getElementById(formId).addEventListener("submit", async (event) => {
    event.preventDefault();
    const file = document.getElementById(fileId).files[0];
    const form = new FormData();
    form.append("file", file);
    try {
      const result = await requestJson(endpoint, { method: "POST", body: form });
      showResult(resultId, formatter(result));
      refreshStats();
    } catch (error) {
      showResult(resultId, error.message, true);
    }
  });
};

setupImageForm("product-form", "product-file", "/classify-product", "product-result", (result) =>
  `${result.predicted_category} (${Math.round(result.confidence_score * 100)}% confidence)`
);
setupImageForm("face-form", "face-file", "/recognize-face", "face-result", (result) => {
  if (result.status === "recognized") return `Recognized: ${result.customer_id} (${result.customer_name})`;
  if (result.status === "no_face_detected") return "No face was detected in this image.";
  return "No matching returning customer was found.";
});

refreshStats();
