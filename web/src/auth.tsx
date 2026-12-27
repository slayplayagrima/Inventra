import { createContext, type ReactNode, useCallback, useContext, useEffect, useState } from "react";
import {
  ApiError,
  del,
  get,
  post,
  type SessionInfo,
  setCsrfToken,
  setSignedOutHandler,
} from "./api";

type State = "checking" | "signed-out" | "signed-in";

interface Auth {
  state: State;
  expiresAt: string | null;
  signIn: (apiKey: string) => Promise<void>;
  signOut: () => Promise<void>;
}

const AuthContext = createContext<Auth | null>(null);

export function AuthProvider({ children }: { children: ReactNode }) {
  const [state, setState] = useState<State>("checking");
  const [expiresAt, setExpiresAt] = useState<string | null>(null);

  const accept = useCallback((session: SessionInfo) => {
    setCsrfToken(session.csrf_token);
    setExpiresAt(session.expires_at);
    setState("signed-in");
  }, []);

  const drop = useCallback(() => {
    setCsrfToken(null);
    setExpiresAt(null);
    setState("signed-out");
  }, []);

  useEffect(() => {
    setSignedOutHandler(drop);
    get<SessionInfo>("/session").then(accept, drop);
    return () => setSignedOutHandler(null);
  }, [accept, drop]);

  const signIn = useCallback(
    async (apiKey: string) => {
      accept(await post<SessionInfo>("/session", { api_key: apiKey }));
    },
    [accept],
  );

  const signOut = useCallback(async () => {
    try {
      await del<void>("/session");
    } catch (e) {
      if (!(e instanceof ApiError)) throw e;
    }
    drop();
  }, [drop]);

  return (
    <AuthContext.Provider value={{ state, expiresAt, signIn, signOut }}>
      {children}
    </AuthContext.Provider>
  );
}

export function useAuth(): Auth {
  const auth = useContext(AuthContext);
  if (!auth) throw new Error("useAuth outside AuthProvider");
  return auth;
}
