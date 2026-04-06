from __future__ import annotations

import itertools
import tkinter as tk
from dataclasses import dataclass
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk


try:
    RESAMPLE_LANCZOS = Image.Resampling.LANCZOS
except AttributeError:
    RESAMPLE_LANCZOS = Image.LANCZOS


@dataclass
class CircleResult:
    cx: float
    cy: float
    radius: float


@dataclass
class MeasurementLine:
    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def length(self) -> float:
        return float(np.hypot(self.x2 - self.x1, self.y2 - self.y1))


@dataclass
class CalibrationResult:
    best_params: dict[str, float | int | bool]
    best_circle: CircleResult | None
    circles: list[CircleResult]
    best_score: float
    diameter_error: float
    candidate_count: int
    success: bool
    failure_reason: str | None


@dataclass
class RoiRect:
    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1

    def normalized(self) -> "RoiRect":
        return RoiRect(
            min(self.x1, self.x2),
            min(self.y1, self.y2),
            max(self.x1, self.x2),
            max(self.y1, self.y2),
        )


def build_edge_drawing(params_dict: dict[str, float | int | bool]) -> cv2.ximgproc.EdgeDrawing:
    ed = cv2.ximgproc.createEdgeDrawing()
    params = ed.Params()
    for key, value in params_dict.items():
        setattr(params, key, value)
    ed.setParams(params)
    return ed


def detect_circles_in_roi(
    image_bgr: np.ndarray,
    roi: RoiRect,
    params_dict: dict[str, float | int | bool],
) -> list[CircleResult]:
    roi = roi.normalized()
    gray = cv2.cvtColor(image_bgr[roi.y1:roi.y2, roi.x1:roi.x2], cv2.COLOR_BGR2GRAY)

    if gray.size == 0:
        return []

    ed = build_edge_drawing(params_dict)
    ed.detectEdges(gray)
    ellipses = ed.detectEllipses()

    if ellipses is None or np.size(ellipses) == 0:
        return []

    circles: list[CircleResult] = []
    for item in np.asarray(ellipses).reshape(-1, 6):
        center_x, center_y, radius, _, _, _ = map(float, item)
        if radius <= 0:
            continue
        circles.append(
            CircleResult(
                cx=roi.x1 + center_x,
                cy=roi.y1 + center_y,
                radius=radius,
            )
        )
    return circles


def evaluate_calibration_candidate(
    circles: list[CircleResult],
    target_diameter: float,
    tolerance: float,
) -> tuple[CircleResult | None, float, float, int, bool, str | None]:
    if not circles:
        return None, float("inf"), float("inf"), 0, False, "no_candidate"

    best_circle = min(circles, key=lambda circle: abs((2.0 * circle.radius) - target_diameter))
    diameter_error = abs((2.0 * best_circle.radius) - target_diameter)
    candidate_count = len(circles)
    count_penalty = max(0, candidate_count - 1) * 6.0
    tolerance_penalty = max(0.0, diameter_error - tolerance) * 2.0
    score = diameter_error + count_penalty + tolerance_penalty
    success = diameter_error <= tolerance and candidate_count <= 3

    failure_reason = None
    if diameter_error > tolerance:
        failure_reason = "diameter_out_of_tolerance"
    elif candidate_count > 3:
        failure_reason = "multiple_ambiguous_candidates"

    return best_circle, score, diameter_error, candidate_count, success, failure_reason


def generate_coarse_search_space() -> dict[str, list[float | int | bool]]:
    return {
        "GradientThresholdValue": [8, 14, 20, 30],
        "AnchorThresholdValue": [0, 4, 8],
        "Sigma": [0.8, 1.2, 1.6],
        "MinPathLength": [4, 8, 12],
        "NFAValidation": [False, True],
        "MaxErrorThreshold": [1.3, 1.9, 2.5],
    }


def generate_refine_search_space(best_params: dict[str, float | int | bool]) -> dict[str, list[float | int | bool]]:
    gradient = int(best_params["GradientThresholdValue"])
    anchor = int(best_params["AnchorThresholdValue"])
    sigma = float(best_params["Sigma"])
    min_path = int(best_params["MinPathLength"])
    max_error = float(best_params["MaxErrorThreshold"])
    nfa_validation = bool(best_params["NFAValidation"])

    return {
        "GradientThresholdValue": sorted({max(0, gradient - 4), gradient, gradient + 4}),
        "AnchorThresholdValue": sorted({max(0, anchor - 2), anchor, anchor + 2}),
        "Sigma": sorted({round(max(0.5, sigma - 0.2), 2), round(sigma, 2), round(sigma + 0.2, 2)}),
        "MinPathLength": sorted({max(1, min_path - 2), min_path, min_path + 2}),
        "NFAValidation": [nfa_validation],
        "MaxErrorThreshold": sorted(
            {round(max(1.0, max_error - 0.3), 2), round(max_error, 2), round(max_error + 0.3, 2)}
        ),
    }


def search_best_calibration(
    image_bgr: np.ndarray,
    roi: RoiRect,
    base_params: dict[str, float | int | bool],
    target_diameter: float,
    tolerance: float,
) -> CalibrationResult:
    best_result: CalibrationResult | None = None

    def update_best(params: dict[str, float | int | bool], circles: list[CircleResult]) -> None:
        nonlocal best_result
        best_circle, score, diameter_error, candidate_count, success, failure_reason = (
            evaluate_calibration_candidate(circles, target_diameter, tolerance)
        )
        candidate = CalibrationResult(
            best_params=params.copy(),
            best_circle=best_circle,
            circles=circles,
            best_score=score,
            diameter_error=diameter_error,
            candidate_count=candidate_count,
            success=success,
            failure_reason=failure_reason,
        )
        if best_result is None:
            best_result = candidate
            return
        current_key = (candidate.best_score, candidate.diameter_error, candidate.candidate_count)
        best_key = (best_result.best_score, best_result.diameter_error, best_result.candidate_count)
        if current_key < best_key:
            best_result = candidate

    current_circles = detect_circles_in_roi(image_bgr, roi, base_params)
    update_best(base_params, current_circles)

    coarse_space = generate_coarse_search_space()
    coarse_keys = list(coarse_space.keys())
    for values in itertools.product(*(coarse_space[key] for key in coarse_keys)):
        params = base_params.copy()
        params.update(dict(zip(coarse_keys, values)))
        circles = detect_circles_in_roi(image_bgr, roi, params)
        update_best(params, circles)

    assert best_result is not None
    refine_space = generate_refine_search_space(best_result.best_params)
    refine_keys = list(refine_space.keys())
    for values in itertools.product(*(refine_space[key] for key in refine_keys)):
        params = best_result.best_params.copy()
        params.update(dict(zip(refine_keys, values)))
        circles = detect_circles_in_roi(image_bgr, roi, params)
        update_best(params, circles)

    assert best_result is not None
    if best_result.failure_reason is None and not best_result.success:
        best_result.failure_reason = "calibration_failed"
    return best_result


class EDCirclesApp:
    PARAM_SPECS = (
        ("GradientThresholdValue", int),
        ("AnchorThresholdValue", int),
        ("MinPathLength", int),
        ("MinLineLength", int),
        ("Sigma", float),
        ("MaxErrorThreshold", float),
        ("LineFitErrorThreshold", float),
        ("MaxDistanceBetweenTwoLines", float),
        ("ScanInterval", int),
    )

    BOOL_PARAM_SPECS = (
        ("NFAValidation", bool),
        ("PFmode", bool),
        ("SumFlag", bool),
    )

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("EDCircles ROI Tester")
        self.root.geometry("1400x900")

        self.image_bgr: np.ndarray | None = None
        self.image_rgb: np.ndarray | None = None
        self.image_path: Path | None = None
        self.display_photo: ImageTk.PhotoImage | None = None
        self.scale = 1.0
        self.min_scale = 0.05
        self.max_scale = 8.0

        self.roi: RoiRect | None = None
        self.drag_start: tuple[int, int] | None = None
        self.measurement_drag_start: tuple[int, int] | None = None
        self.circle_results: list[CircleResult] = []
        self.best_circle: CircleResult | None = None
        self.measurement: MeasurementLine | None = None
        self.results_visible = True

        self.image_item_id: int | None = None
        self.roi_item_id: int | None = None
        self.circle_item_ids: list[int] = []
        self.measurement_item_ids: list[int] = []
        self.best_circle_item_ids: list[int] = []
        self.is_panning = False

        self.status_var = tk.StringVar(value="Open an image to begin.")
        self.calibration_summary_var = tk.StringVar(value="Calibration: not run")
        self.target_diameter_var = tk.DoubleVar(value=0.0)
        self.tolerance_var = tk.DoubleVar(value=2.0)
        self.param_vars: dict[str, tk.Variable] = {}

        self._build_ui()
        self._load_default_params()

    def _build_ui(self) -> None:
        self.root.columnconfigure(1, weight=1)
        self.root.rowconfigure(0, weight=1)

        controls = ttk.Frame(self.root, padding=12)
        controls.grid(row=0, column=0, sticky="ns")

        viewer = ttk.Frame(self.root, padding=(0, 12, 12, 12))
        viewer.grid(row=0, column=1, sticky="nsew")
        viewer.columnconfigure(0, weight=1)
        viewer.rowconfigure(0, weight=1)

        ttk.Label(controls, text="Image").grid(row=0, column=0, sticky="w")
        ttk.Button(controls, text="Open Image", command=self.open_image).grid(
            row=1, column=0, sticky="ew", pady=(4, 4)
        )
        ttk.Button(controls, text="Fit Window", command=self.fit_to_window).grid(
            row=2, column=0, sticky="ew", pady=4
        )
        ttk.Button(controls, text="Actual Size", command=lambda: self.set_scale(1.0)).grid(
            row=3, column=0, sticky="ew", pady=4
        )

        ttk.Separator(controls, orient="horizontal").grid(
            row=4, column=0, sticky="ew", pady=10
        )

        ttk.Label(controls, text="ROI / Detection").grid(row=5, column=0, sticky="w")
        ttk.Button(controls, text="Clear ROI", command=self.clear_roi).grid(
            row=6, column=0, sticky="ew", pady=(4, 4)
        )
        ttk.Button(controls, text="Clear Results", command=self.clear_results).grid(
            row=7, column=0, sticky="ew", pady=4
        )
        ttk.Button(controls, text="Detect Circles", command=self.detect_circles).grid(
            row=8, column=0, sticky="ew", pady=4
        )
        self.toggle_results_button = ttk.Button(
            controls,
            text="Hide Results",
            command=self.toggle_results_visibility,
        )
        self.toggle_results_button.grid(row=9, column=0, sticky="ew", pady=(4, 12))

        ttk.Label(controls, text="Calibration").grid(row=10, column=0, sticky="w")
        calibration_frame = ttk.Frame(controls)
        calibration_frame.grid(row=11, column=0, sticky="ew")
        calibration_frame.columnconfigure(1, weight=1)
        ttk.Label(calibration_frame, text="Target Diameter (px)").grid(row=0, column=0, sticky="w", pady=2)
        ttk.Entry(calibration_frame, textvariable=self.target_diameter_var, width=14).grid(
            row=0, column=1, sticky="ew", padx=(8, 0), pady=2
        )
        ttk.Label(calibration_frame, text="Tolerance (px)").grid(row=1, column=0, sticky="w", pady=2)
        ttk.Entry(calibration_frame, textvariable=self.tolerance_var, width=14).grid(
            row=1, column=1, sticky="ew", padx=(8, 0), pady=2
        )
        ttk.Button(calibration_frame, text="Auto Calibrate", command=self.auto_calibrate).grid(
            row=2, column=0, columnspan=2, sticky="ew", pady=(6, 2)
        )
        ttk.Label(
            calibration_frame,
            textvariable=self.calibration_summary_var,
            justify="left",
            wraplength=240,
        ).grid(row=3, column=0, columnspan=2, sticky="ew", pady=(6, 8))

        ttk.Label(controls, text="EdgeDrawing Params").grid(row=12, column=0, sticky="w")

        params_frame = ttk.Frame(controls)
        params_frame.grid(row=13, column=0, sticky="ew")
        params_frame.columnconfigure(1, weight=1)

        row_idx = 0
        for name, caster in self.PARAM_SPECS:
            ttk.Label(params_frame, text=name).grid(row=row_idx, column=0, sticky="w", pady=2)
            var: tk.Variable
            if caster is int:
                var = tk.IntVar()
                widget = ttk.Spinbox(
                    params_frame,
                    from_=0,
                    to=9999,
                    increment=1,
                    textvariable=var,
                    width=12,
                )
            else:
                var = tk.DoubleVar()
                widget = ttk.Entry(params_frame, textvariable=var, width=14)
            widget.grid(row=row_idx, column=1, sticky="ew", pady=2, padx=(8, 0))
            self.param_vars[name] = var
            row_idx += 1

        for name, _ in self.BOOL_PARAM_SPECS:
            var = tk.BooleanVar()
            check = ttk.Checkbutton(params_frame, text=name, variable=var)
            check.grid(row=row_idx, column=0, columnspan=2, sticky="w", pady=2)
            self.param_vars[name] = var
            row_idx += 1

        ttk.Button(controls, text="Reset Params", command=self._load_default_params).grid(
            row=14, column=0, sticky="ew", pady=(10, 0)
        )

        self.canvas = tk.Canvas(viewer, background="#1b1b1b", highlightthickness=0)
        self.canvas.grid(row=0, column=0, sticky="nsew")

        x_scroll = ttk.Scrollbar(viewer, orient="horizontal", command=self.canvas.xview)
        y_scroll = ttk.Scrollbar(viewer, orient="vertical", command=self.canvas.yview)
        x_scroll.grid(row=1, column=0, sticky="ew")
        y_scroll.grid(row=0, column=1, sticky="ns")
        self.canvas.configure(xscrollcommand=x_scroll.set, yscrollcommand=y_scroll.set)

        status = ttk.Label(self.root, textvariable=self.status_var, anchor="w", padding=(12, 0, 12, 8))
        status.grid(row=1, column=0, columnspan=2, sticky="ew")

        self.canvas.bind("<ButtonPress-1>", self.on_left_button_down)
        self.canvas.bind("<B1-Motion>", self.on_left_button_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_left_button_up)
        self.canvas.bind("<MouseWheel>", self.on_mousewheel)
        self.canvas.bind("<ButtonPress-2>", self.on_middle_button_down)
        self.canvas.bind("<B2-Motion>", self.on_middle_button_drag)
        self.canvas.bind("<ButtonRelease-2>", self.on_middle_button_up)
        self.canvas.bind("<Configure>", self.on_canvas_configure)
        self.root.bind("<Control-o>", lambda _event: self.open_image())
        self.root.bind("<Control-0>", lambda _event: self.fit_to_window())

    def _load_default_params(self) -> None:
        ed = cv2.ximgproc.createEdgeDrawing()
        params = ed.Params()
        for name, _ in self.PARAM_SPECS:
            self.param_vars[name].set(getattr(params, name))
        for name, _ in self.BOOL_PARAM_SPECS:
            self.param_vars[name].set(bool(getattr(params, name)))

    def _get_params(self) -> dict[str, float | int | bool]:
        params: dict[str, float | int | bool] = {}
        for name, caster in self.PARAM_SPECS:
            try:
                params[name] = caster(self.param_vars[name].get())
            except (ValueError, tk.TclError) as exc:
                raise ValueError(f"Invalid value for {name}") from exc
        for name, _ in self.BOOL_PARAM_SPECS:
            params[name] = bool(self.param_vars[name].get())
        return params

    def open_image(self) -> None:
        file_path = filedialog.askopenfilename(
            title="Select an image",
            filetypes=[
                ("Image Files", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp"),
                ("All Files", "*.*"),
            ],
        )
        if not file_path:
            return

        image_bgr = cv2.imread(file_path, cv2.IMREAD_COLOR)
        if image_bgr is None:
            messagebox.showerror("Open Image", "Failed to read the selected image.")
            return

        self.image_bgr = image_bgr
        self.image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        self.image_path = Path(file_path)
        self.roi = None
        self.circle_results = []
        self.best_circle = None
        self.measurement = None
        self.drag_start = None
        self.measurement_drag_start = None
        self.scale = 1.0
        self.calibration_summary_var.set("Calibration: not run")
        self.refresh_view()
        self.fit_to_window()
        self.status_var.set(
            f"Loaded {self.image_path.name}. Left drag to set ROI. Ctrl+left drag to measure diameter."
        )

    def on_canvas_configure(self, _event: tk.Event) -> None:
        if self.image_rgb is not None and self.display_photo is None:
            self.fit_to_window()

    def on_mousewheel(self, event: tk.Event) -> None:
        if self.image_rgb is None:
            return
        factor = 1.1 if event.delta > 0 else 0.9
        self.zoom_by(factor)

    def on_middle_button_down(self, event: tk.Event) -> None:
        if self.image_rgb is None:
            return
        self.is_panning = True
        self.canvas.scan_mark(event.x, event.y)
        self.canvas.configure(cursor="fleur")
        self.status_var.set("Panning: drag with the middle mouse button.")

    def on_middle_button_drag(self, event: tk.Event) -> None:
        if self.image_rgb is None or not self.is_panning:
            return
        self.canvas.scan_dragto(event.x, event.y, gain=1)

    def on_middle_button_up(self, _event: tk.Event) -> None:
        if not self.is_panning:
            return
        self.is_panning = False
        self.canvas.configure(cursor="")
        self.status_var.set(f"Pan finished. Zoom: {self.scale:.2f}x.")

    def zoom_by(self, factor: float) -> None:
        self.set_scale(self.scale * factor)

    def set_scale(self, scale: float) -> None:
        if self.image_rgb is None:
            return
        self.scale = min(max(scale, self.min_scale), self.max_scale)
        self.refresh_view()
        self.status_var.set(f"Zoom: {self.scale:.2f}x")

    def fit_to_window(self) -> None:
        if self.image_rgb is None:
            return
        self.root.update_idletasks()
        canvas_width = max(self.canvas.winfo_width(), 1)
        canvas_height = max(self.canvas.winfo_height(), 1)
        image_height, image_width = self.image_rgb.shape[:2]
        scale = min(canvas_width / image_width, canvas_height / image_height)
        self.set_scale(min(scale, 1.0))

    def refresh_view(self) -> None:
        if self.image_rgb is None:
            self.canvas.delete("all")
            self.display_photo = None
            return

        image = Image.fromarray(self.image_rgb)
        display_size = (
            max(1, int(round(image.width * self.scale))),
            max(1, int(round(image.height * self.scale))),
        )
        display_image = image.resize(display_size, RESAMPLE_LANCZOS)
        self.display_photo = ImageTk.PhotoImage(display_image)

        self.canvas.delete("all")
        self.image_item_id = self.canvas.create_image(0, 0, image=self.display_photo, anchor="nw")
        self.canvas.configure(scrollregion=(0, 0, display_size[0], display_size[1]))

        self._draw_roi()
        self._draw_circles()
        self._draw_best_circle()
        self._draw_measurement()

    def clear_roi(self) -> None:
        self.roi = None
        self.drag_start = None
        self._draw_roi()
        self.status_var.set("ROI cleared.")

    def clear_results(self) -> None:
        self.circle_results = []
        self.best_circle = None
        self._draw_circles()
        self._draw_best_circle()
        self.status_var.set("Detection results cleared.")

    def toggle_results_visibility(self) -> None:
        self.results_visible = not self.results_visible
        self.toggle_results_button.configure(
            text="Hide Results" if self.results_visible else "Show Results"
        )
        self._draw_circles()
        self._draw_best_circle()
        if self.results_visible:
            self.status_var.set("Results shown.")
        else:
            self.status_var.set("Results hidden.")

    def on_left_button_down(self, event: tk.Event) -> None:
        if self.image_rgb is None:
            return
        x, y = self._canvas_event_to_image_xy(event)
        if self._is_ctrl_pressed(event):
            self.measurement_drag_start = (x, y)
            self.measurement = MeasurementLine(x, y, x, y)
            self._draw_measurement()
            self.status_var.set("Measuring diameter: release left button to clear the preview.")
            return

        self.drag_start = (x, y)
        self.roi = RoiRect(x, y, x, y)
        self._draw_roi()

    def on_left_button_drag(self, event: tk.Event) -> None:
        if self.image_rgb is None:
            return
        x, y = self._canvas_event_to_image_xy(event)
        if self.measurement_drag_start is not None:
            start_x, start_y = self.measurement_drag_start
            self.measurement = MeasurementLine(start_x, start_y, x, y)
            self._draw_measurement()
            self.status_var.set(f"Measured diameter preview: {self.measurement.length:.2f} px")
            return

        if self.drag_start is None:
            return

        start_x, start_y = self.drag_start
        self.roi = RoiRect(start_x, start_y, x, y)
        self._draw_roi()

    def on_left_button_up(self, event: tk.Event) -> None:
        if self.image_rgb is None:
            return
        x, y = self._canvas_event_to_image_xy(event)
        if self.measurement_drag_start is not None:
            start_x, start_y = self.measurement_drag_start
            measurement = MeasurementLine(start_x, start_y, x, y)
            self.measurement_drag_start = None
            self.measurement = None
            self._draw_measurement()
            if measurement.length >= 1:
                self.status_var.set(f"Measured diameter: {measurement.length:.2f} px")
            return

        if self.drag_start is None:
            return

        start_x, start_y = self.drag_start
        self.drag_start = None
        roi = RoiRect(start_x, start_y, x, y).normalized()
        if roi.width < 5 or roi.height < 5:
            self.roi = None
            self._draw_roi()
            self.status_var.set("ROI too small. Drag a larger rectangle.")
            return

        self.roi = roi
        self.circle_results = []
        self.best_circle = None
        self._draw_roi()
        self._draw_circles()
        self._draw_best_circle()
        self.status_var.set(
            f"ROI set: x={roi.x1}:{roi.x2}, y={roi.y1}:{roi.y2}, size={roi.width}x{roi.height}"
        )

    def detect_circles(self) -> None:
        if self.image_bgr is None:
            messagebox.showinfo("Detect Circles", "Open an image first.")
            return
        if self.roi is None:
            messagebox.showinfo("Detect Circles", "Draw a ROI first.")
            return

        try:
            params = self._get_params()
        except ValueError as exc:
            messagebox.showerror("Invalid Parameters", str(exc))
            return

        try:
            circles = detect_circles_in_roi(self.image_bgr, self.roi, params)
        except cv2.error as exc:
            messagebox.showerror("OpenCV Error", str(exc))
            return

        self.circle_results = circles
        self.best_circle = None
        self._draw_circles()
        self._draw_best_circle()
        self.status_var.set(f"Detected {len(circles)} circle(s) inside the ROI.")

    def auto_calibrate(self) -> None:
        if self.image_bgr is None:
            messagebox.showinfo("Auto Calibrate", "Open an image first.")
            return
        if self.roi is None:
            messagebox.showinfo("Auto Calibrate", "Draw a ROI first.")
            return

        try:
            target_diameter = float(self.target_diameter_var.get())
            tolerance = float(self.tolerance_var.get())
        except (ValueError, tk.TclError):
            messagebox.showerror("Calibration Inputs", "Target diameter and tolerance must be numeric.")
            return

        if target_diameter <= 0:
            messagebox.showerror("Calibration Inputs", "Target diameter must be greater than 0.")
            return
        if tolerance < 0:
            messagebox.showerror("Calibration Inputs", "Tolerance must be 0 or greater.")
            return

        base_params = self._get_params()
        self.root.configure(cursor="watch")
        self.status_var.set("Auto calibration in progress...")
        self.root.update_idletasks()
        try:
            result = search_best_calibration(
                self.image_bgr,
                self.roi,
                base_params,
                target_diameter=target_diameter,
                tolerance=tolerance,
            )
        except cv2.error as exc:
            self.root.configure(cursor="")
            messagebox.showerror("Auto Calibrate", str(exc))
            return
        finally:
            self.root.configure(cursor="")

        self._apply_params(result.best_params)
        self.circle_results = result.circles
        self.best_circle = result.best_circle
        self._draw_circles()
        self._draw_best_circle()

        status = "success" if result.success else f"fail ({result.failure_reason})"
        self.calibration_summary_var.set(
            "Calibration result:\n"
            f"status: {status}\n"
            f"score: {result.best_score:.2f}\n"
            f"diameter error: {result.diameter_error:.2f} px\n"
            f"candidate count: {result.candidate_count}"
        )

        if result.best_circle is not None:
            diameter = result.best_circle.radius * 2.0
            self.status_var.set(
                f"Auto calibration {status}. Best diameter={diameter:.2f} px, "
                f"error={result.diameter_error:.2f} px, candidates={result.candidate_count}."
            )
        else:
            self.status_var.set(f"Auto calibration {status}. No valid circle candidate found.")

    def _apply_params(self, params: dict[str, float | int | bool]) -> None:
        for name, caster in self.PARAM_SPECS:
            self.param_vars[name].set(caster(params[name]))
        for name, _ in self.BOOL_PARAM_SPECS:
            self.param_vars[name].set(bool(params[name]))

    def _draw_roi(self) -> None:
        if self.roi_item_id is not None:
            self.canvas.delete(self.roi_item_id)
            self.roi_item_id = None

        if self.roi is None or self.image_rgb is None:
            return

        roi = self.roi.normalized()
        x1, y1 = self._image_to_canvas_xy(roi.x1, roi.y1)
        x2, y2 = self._image_to_canvas_xy(roi.x2, roi.y2)
        self.roi_item_id = self.canvas.create_rectangle(
            x1,
            y1,
            x2,
            y2,
            outline="#00d7ff",
            width=2,
            dash=(6, 3),
        )

    def _draw_circles(self) -> None:
        for item_id in self.circle_item_ids:
            self.canvas.delete(item_id)
        self.circle_item_ids.clear()

        if self.image_rgb is None or not self.results_visible:
            return

        for index, circle in enumerate(self.circle_results, start=1):
            radius = circle.radius * self.scale
            cx, cy = self._image_to_canvas_xy(circle.cx, circle.cy)
            item_id = self.canvas.create_oval(
                cx - radius,
                cy - radius,
                cx + radius,
                cy + radius,
                outline="#7CFC00",
                width=2,
            )
            label_id = self.canvas.create_text(
                cx,
                cy - radius - 10,
                text=str(index),
                fill="#7CFC00",
                font=("TkDefaultFont", 10, "bold"),
            )
            self.circle_item_ids.extend([item_id, label_id])

    def _draw_measurement(self) -> None:
        for item_id in self.measurement_item_ids:
            self.canvas.delete(item_id)
        self.measurement_item_ids.clear()

        if self.image_rgb is None or self.measurement is None:
            return

        x1, y1 = self._image_to_canvas_xy(self.measurement.x1, self.measurement.y1)
        x2, y2 = self._image_to_canvas_xy(self.measurement.x2, self.measurement.y2)
        line_id = self.canvas.create_line(
            x1,
            y1,
            x2,
            y2,
            fill="#ffd54f",
            width=2,
        )
        endpoint_radius = 4
        start_id = self.canvas.create_oval(
            x1 - endpoint_radius,
            y1 - endpoint_radius,
            x1 + endpoint_radius,
            y1 + endpoint_radius,
            outline="#ffd54f",
            fill="#ffd54f",
        )
        end_id = self.canvas.create_oval(
            x2 - endpoint_radius,
            y2 - endpoint_radius,
            x2 + endpoint_radius,
            y2 + endpoint_radius,
            outline="#ffd54f",
            fill="#ffd54f",
        )
        label_id = self.canvas.create_text(
            (x1 + x2) / 2,
            (y1 + y2) / 2 - 12,
            text=f"{self.measurement.length:.2f} px",
            fill="#ffd54f",
            font=("TkDefaultFont", 10, "bold"),
        )
        self.measurement_item_ids.extend([line_id, start_id, end_id, label_id])

    def _draw_best_circle(self) -> None:
        for item_id in self.best_circle_item_ids:
            self.canvas.delete(item_id)
        self.best_circle_item_ids.clear()

        if self.image_rgb is None or self.best_circle is None or not self.results_visible:
            return

        radius = self.best_circle.radius * self.scale
        cx, cy = self._image_to_canvas_xy(self.best_circle.cx, self.best_circle.cy)
        circle_id = self.canvas.create_oval(
            cx - radius,
            cy - radius,
            cx + radius,
            cy + radius,
            outline="#ff7043",
            width=3,
        )
        label_id = self.canvas.create_text(
            cx,
            cy + radius + 12,
            text="Best",
            fill="#ff7043",
            font=("TkDefaultFont", 10, "bold"),
        )
        self.best_circle_item_ids.extend([circle_id, label_id])

    def _canvas_event_to_image_xy(self, event: tk.Event) -> tuple[int, int]:
        if self.image_rgb is None:
            return (0, 0)
        image_height, image_width = self.image_rgb.shape[:2]
        canvas_x = self.canvas.canvasx(event.x)
        canvas_y = self.canvas.canvasy(event.y)
        image_x = int(np.clip(round(canvas_x / self.scale), 0, image_width - 1))
        image_y = int(np.clip(round(canvas_y / self.scale), 0, image_height - 1))
        return image_x, image_y

    def _image_to_canvas_xy(self, x: float, y: float) -> tuple[float, float]:
        return x * self.scale, y * self.scale

    @staticmethod
    def _is_ctrl_pressed(event: tk.Event) -> bool:
        return bool(event.state & 0x0004)


def main() -> None:
    root = tk.Tk()
    style = ttk.Style(root)
    if "vista" in style.theme_names():
        style.theme_use("vista")
    app = EDCirclesApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
