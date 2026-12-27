import { useEffect } from "react";
import { AuthProvider, useAuth } from "./auth";
import { Layout } from "./components/Layout";
import { Loading } from "./components/States";
import { HomePage } from "./pages/Home";
import { ItemPage } from "./pages/Item";
import { NotFoundPage } from "./pages/NotFound";
import { OrdersPage, PlansPage } from "./pages/Orders";
import { RunDetailPage, RunsPage } from "./pages/Runs";
import { RunPage } from "./pages/Run";
import { SignInPage } from "./pages/SignIn";
import { StockPage } from "./pages/Stock";
import { UploadPage } from "./pages/Upload";
import { match, useLocation } from "./router";

const TITLES: [string, string][] = [
  ["upload", "Upload"],
  ["run", "Run"],
  ["plans", "Orders"],
  ["stock", "Stock count"],
  ["runs", "Runs"],
];

function Routes() {
  const { path } = useLocation();
  useEffect(() => {
    const section = path.split("/")[1] ?? "";
    const title = TITLES.find(([p]) => p === section)?.[1];
    document.title = title ? `${title} · Inventra` : "Inventra";
  }, [path]);
  let m: Record<string, string> | null;
  if (path === "/") return <HomePage />;
  if (match("/upload", path)) return <UploadPage />;
  if (match("/run", path)) return <RunPage />;
  if (match("/plans", path)) return <PlansPage />;
  if ((m = match("/plans/:runId", path))) return <OrdersPage runId={m.runId as string} />;
  if ((m = match("/plans/:runId/series/:seriesId", path)))
    return <ItemPage runId={m.runId as string} seriesId={m.seriesId as string} />;
  if (match("/stock", path)) return <StockPage />;
  if (match("/runs", path)) return <RunsPage />;
  if ((m = match("/runs/:runId", path))) return <RunDetailPage runId={m.runId as string} />;
  return <NotFoundPage />;
}

function Gate() {
  const { state } = useAuth();
  if (state === "checking") return <Loading label="Checking your session…" />;
  if (state === "signed-out") return <SignInPage />;
  return (
    <Layout>
      <Routes />
    </Layout>
  );
}

export function App() {
  return (
    <AuthProvider>
      <Gate />
    </AuthProvider>
  );
}
