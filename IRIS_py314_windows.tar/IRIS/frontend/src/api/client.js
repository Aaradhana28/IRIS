import axios from "axios";

const BASE_URL = import.meta.env.VITE_API_URL || "http://localhost:5000/api";

const client = axios.create({ baseURL: BASE_URL, timeout: 60000 });

export const api = {
  health: () => client.get("/health"),

  upload: (file, onProgress) => {
    const form = new FormData();
    form.append("file", file);
    return client.post("/upload", form, {
      headers: { "Content-Type": "multipart/form-data" },
      onUploadProgress: (e) => onProgress?.(Math.round((e.loaded * 100) / e.total)),
    });
  },

  enhance: (jobId, options) => client.post("/enhance", { job_id: jobId, options }),

  colorize: (jobId, model) => client.post("/colorize", { job_id: jobId, model }),

  detect: (jobId) => client.post("/detect", { job_id: jobId }),

  evaluate: (jobId) => client.post("/evaluate", { job_id: jobId }),

  history: () => client.get("/history"),

  getSettings: () => client.get("/settings"),

  updateSettings: (enhancement_defaults) => client.post("/settings", { enhancement_defaults }),

  downloadUrl: (jobId, stage) => `${BASE_URL}/download/${jobId}/${stage}`,

  imageUrl: (jobId, stage) => `${BASE_URL}/download/${jobId}/${stage}`,
};

export default client;
