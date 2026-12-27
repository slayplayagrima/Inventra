import { Page } from "../components/Layout";
import { Link } from "../router";

export function NotFoundPage() {
  return (
    <Page title="Page not found">
      <p>
        There is nothing at this address. <Link to="/">Go to the home page</Link>.
      </p>
    </Page>
  );
}
