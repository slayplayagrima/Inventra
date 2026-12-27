import { type FormEvent, useState } from "react";
import { ApiError } from "../api";
import { useAuth } from "../auth";
import { ErrorBox } from "../components/States";

export function SignInPage() {
  const { signIn } = useAuth();
  const [key, setKey] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<ApiError | null>(null);

  const submit = async (event: FormEvent) => {
    event.preventDefault();
    setBusy(true);
    setError(null);
    try {
      await signIn(key);
    } catch (e) {
      setError(e instanceof ApiError ? e : new ApiError(0, String(e)));
      setBusy(false);
    }
  };

  return (
    <main className="signin" id="main">
      <form className="card signin-card" onSubmit={submit}>
        <h1>Inventra</h1>
        <p className="intro">
          Sign in with the access key of this installation. You stay signed in for 12 hours on
          this browser; the key itself is not stored.
        </p>
        <label htmlFor="api-key">Access key</label>
        <input
          id="api-key"
          type="password"
          autoComplete="current-password"
          value={key}
          onChange={(e) => setKey(e.target.value)}
          required
        />
        {error ? (
          <ErrorBox
            title={error.status === 429 ? "Too many attempts" : "Could not sign in"}
            error={error}
          />
        ) : null}
        <button type="submit" disabled={busy || key.length === 0}>
          {busy ? "Signing in…" : "Sign in"}
        </button>
      </form>
    </main>
  );
}
