import { render, screen } from "@testing-library/react";
import { HealthCard } from "../components/HealthCard";
import { ProbabilityBars } from "../components/ProbabilityBars";
import { TrendChart } from "../components/TrendChart";

describe("HealthCard", () => {
  it("shows a detected fault with label and confidence", () => {
    render(<HealthCard latest={{ device_id: "m", running: true, fault_class: "OuterRace", confidence: 0.93, received_at: 0 }} />);
    expect(screen.getByText("Fault detected")).toBeTruthy();
    expect(screen.getByText(/Outer-race defect · 93%/)).toBeTruthy();
  });
  it("shows a stopped motor", () => {
    render(<HealthCard latest={{ device_id: "m", running: false, received_at: 0 }} />);
    expect(screen.getByText("Motor stopped")).toBeTruthy();
  });
});

describe("ProbabilityBars", () => {
  it("sorts classes by probability", () => {
    render(<ProbabilityBars probabilities={{ Normal: 0.1, Ball: 0.7, InnerRace: 0.2 }} />);
    const labels = screen.getAllByText(/defect|Healthy/).map((n) => n.textContent);
    expect(labels).toEqual(["Ball defect", "Inner-race defect", "Healthy"]);
  });
});

describe("TrendChart", () => {
  it("waits for at least two points", () => {
    render(<TrendChart title="Temp" unit="°C" points={[{ t: 1, v: 2 }]} />);
    expect(screen.getByText("Waiting for data…")).toBeTruthy();
  });
  it("renders a line for a series", () => {
    const { container } = render(<TrendChart title="Temp" unit="°C" points={[{ t: 1, v: 2 }, { t: 2, v: 3 }]} />);
    expect(container.querySelector("path.line")).not.toBeNull();
  });
});
