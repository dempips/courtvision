/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      colors: {
        court: {
          bg: "#0b1220",
          panel: "#111827",
          accent: "#22c55e",
          warn: "#f59e0b",
        },
      },
    },
  },
  plugins: [],
};