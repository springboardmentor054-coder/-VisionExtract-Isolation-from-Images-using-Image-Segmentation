import React, { createContext, useContext, useState } from 'react';
import { setReviewerAuthToken } from '../api/client';

interface ReviewerSessionValue {
  operatorLabel: string;
  setOperatorLabel: (label: string) => void;
  reviewerToken: string;
  setReviewerToken: (token: string) => void;
}

const STORAGE_LABEL_KEY = 'visionextract_operator_label';

const ReviewerSessionContext = createContext<ReviewerSessionValue | undefined>(undefined);

export const ReviewerSessionProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [operatorLabel, setOperatorLabelState] = useState<string>(() => {
    return window.localStorage.getItem(STORAGE_LABEL_KEY) || 'catalog_operator';
  });
  // Keep tokens purely in memory (never written to localStorage or VITE_ build variables)
  const [reviewerToken, setReviewerTokenState] = useState<string>('');

  const setOperatorLabel = (label: string) => {
    const clean = label.trim() || 'catalog_operator';
    setOperatorLabelState(clean);
    window.localStorage.setItem(STORAGE_LABEL_KEY, clean);
  };

  const setReviewerToken = (token: string) => {
    const clean = token.trim();
    setReviewerTokenState(clean);
    setReviewerAuthToken(clean);
  };

  return (
    <ReviewerSessionContext.Provider
      value={{ operatorLabel, setOperatorLabel, reviewerToken, setReviewerToken }}
    >
      {children}
    </ReviewerSessionContext.Provider>
  );
};

export function useReviewerSession(): ReviewerSessionValue {
  const ctx = useContext(ReviewerSessionContext);
  if (!ctx) {
    throw new Error('useReviewerSession must be used inside ReviewerSessionProvider');
  }
  return ctx;
}
