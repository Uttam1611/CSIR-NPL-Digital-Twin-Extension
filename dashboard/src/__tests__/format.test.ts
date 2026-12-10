import { fmt, pct, severityOf } from "../lib/format";

describe("format helpers", () => {
  it("formats missing values as a dash", () => {
    expect(fmt(undefined)).toBe("–");
    expect(fmt(null)).toBe("–");
    expect(fmt(1.234, 2)).toBe("1.23");
  });
  it("formats percentages", () => {
    expect(pct(0.876)).toBe("88%");
  });
  it("maps diagnoses to severities", () => {
    expect(severityOf("Normal", 0.9)).toBe("good");
    expect(severityOf("OuterRace", 0.95)).toBe("critical");
    expect(severityOf("Ball", 0.5)).toBe("warning");
    expect(severityOf(null)).toBe("unknown");
  });
});
