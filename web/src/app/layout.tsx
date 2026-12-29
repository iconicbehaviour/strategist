import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "NYU Strategist — 4-Lens RAG",
  description: "Multi-lens strategy assistant grounded in NYU coursework.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body className="min-h-screen antialiased">{children}</body>
    </html>
  );
}
