import "./globals.css";
export const metadata = {
  title: "Research Intelligence | Agentic AI",
  description: "Evidence-backed AI research assistant",
};
export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return <html lang="en"><body>{children}</body></html>;
}
