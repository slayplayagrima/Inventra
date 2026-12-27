import type { ReactNode } from "react";
import { useAuth } from "../auth";
import { Link, useLocation } from "../router";

const NAV = [
  { to: "/", label: "Home" },
  { to: "/upload", label: "Upload" },
  { to: "/run", label: "Run" },
  { to: "/plans", label: "Orders" },
  { to: "/stock", label: "Stock count" },
  { to: "/runs", label: "Runs" },
];

export function Layout({ children }: { children: ReactNode }) {
  const { signOut } = useAuth();
  const { path } = useLocation();
  const section = `/${path.split("/")[1] ?? ""}`;
  const active = (to: string) => to === section;
  return (
    <div className="shell">
      <a className="skip" href="#main">
        Skip to content
      </a>
      <header className="topbar">
        <Link to="/" className="brand">
          Inventra
        </Link>
        <nav aria-label="Main">
          {NAV.map((n) => (
            <Link key={n.to} to={n.to} aria-current={active(n.to) ? "page" : undefined}>
              {n.label}
            </Link>
          ))}
        </nav>
        <button type="button" className="link" onClick={() => void signOut()}>
          Sign out
        </button>
      </header>
      <main id="main" tabIndex={-1}>
        {children}
      </main>
      <footer className="footer">
        Demo: recorded sales stand in for demand, so demand during stockouts is understated.
        Uncertainty is labelled with where it was calibrated.
      </footer>
    </div>
  );
}

export function Page({
  title,
  intro,
  actions,
  children,
}: {
  title: string;
  intro?: ReactNode;
  actions?: ReactNode;
  children: ReactNode;
}) {
  return (
    <section className="page">
      <div className="page-head">
        <div>
          <h1>{title}</h1>
          {intro ? <p className="intro">{intro}</p> : null}
        </div>
        {actions ? <div className="page-actions">{actions}</div> : null}
      </div>
      {children}
    </section>
  );
}
