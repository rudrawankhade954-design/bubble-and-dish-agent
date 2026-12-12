// Split-deployment settings for the temporary demonstration.
// Leave both values empty when the app serves its own frontend on Render.
// For a separately hosted frontend, replace them with the backend URLs, e.g.:
//   apiBaseUrl: "https://bubble-and-dish-agent.onrender.com",
//   wsBaseUrl: "wss://bubble-and-dish-agent.onrender.com"
// No credentials belong here; the AI key stays on the backend only.
window.BUBBLE_DISH_CONFIG = {
  apiBaseUrl: "",
  wsBaseUrl: ""
};
