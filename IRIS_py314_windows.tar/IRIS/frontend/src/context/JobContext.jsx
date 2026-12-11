import { createContext, useContext, useState } from "react";

const JobContext = createContext(null);

export function JobProvider({ children }) {
  const [job, setJob] = useState(null);
  // job shape: { jobId, width, height, model, confidence, detections, report, stages: {} }

  const updateJob = (patch) => setJob((prev) => ({ ...(prev || {}), ...patch }));
  const resetJob = () => setJob(null);

  return (
    <JobContext.Provider value={{ job, setJob, updateJob, resetJob }}>
      {children}
    </JobContext.Provider>
  );
}

export function useJob() {
  return useContext(JobContext);
}
