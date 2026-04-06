# 技術規格：OpenCV EdgeDrawing 圓形自動參數校準機制

## 1. 專案概述
本專案旨在為 OpenCV Contrib 的 `cv::ximgproc::EdgeDrawing` 建立一套自動調參機制，用於在指定 ROI 內穩定找出目標圓形。系統需針對 ROI 影像自動搜尋較佳參數組合，並從 `detectEllipses()` 的輸出中篩選出最符合目標直徑的圓形候選。

說明：
- Python 端實際可用的介面為 `cv2.ximgproc.createEdgeDrawing()`、`detectEdges()`、`detectEllipses()`
- `detectEllipses()` 會回傳圓與橢圓的幾何參數，不會直接提供目標半徑限制或官方 confidence score
- 因此「目標圓」判定需由本專案自行完成後處理與評分

## 2. 輸入需求
- 影像輸入：包含目標物體的 ROI 影像，或原圖加上 ROI 座標
- 目標直徑 `P`：預期圓形直徑，單位為像素
- 容許誤差 `tau`：允許的直徑偏差範圍，例如 `±2 px`
- 可選先驗：
  - 預期圓心區域
  - 最小與最大可接受半徑
  - 是否允許破碎圓或部分遮擋

## 3. 偵測流程
1. 由 ROI 影像建立 `EdgeDrawing` 物件並設定參數
2. 對 ROI 執行 `detectEdges()`
3. 呼叫 `detectEllipses()` 取得候選圓/橢圓
4. 針對輸出結果做後處理：
   - 只保留圓形候選
   - 計算直徑 `D = 2r`
   - 若有需要，套用半徑範圍過濾
   - 若有需要，套用圓心位置先驗
5. 以自定義評分函數選出最佳候選與最佳參數組

## 4. 待調參數
第一版建議至少搜尋以下參數，而不是只調單一閾值：

1. `GradientThresholdValue`
   - 類型：int
   - 建議範圍：`[8, 40]`
   - 用途：控制邊緣強度門檻

2. `AnchorThresholdValue`
   - 類型：int
   - 建議範圍：`[0, 10]`
   - 用途：控制 anchor 點選擇門檻

3. `Sigma`
   - 類型：float
   - 建議範圍：`[0.8, 2.0]`
   - 用途：控制內部平滑程度

4. `MinPathLength`
   - 類型：int
   - 建議範圍：`[4, 20]`
   - 用途：控制最短邊段長度，對破碎圓很重要

5. `NFAValidation`
   - 類型：bool
   - 建議範圍：`{True, False}`
   - 用途：控制是否啟用 NFA 驗證；關閉時通常召回率較高，但誤檢也會增加

6. `MaxErrorThreshold`
   - 類型：float
   - 建議範圍：`[1.3, 2.5]`
   - 用途：控制幾何擬合容忍度

可選進階參數：
- `LineFitErrorThreshold`
- `MaxDistanceBetweenTwoLines`
- `ScanInterval`

## 5. 評分函數
不得假設 OpenCV 會回傳官方 confidence score。系統應自行定義評分函數。

建議第一版使用：

```text
score(theta) =
    min_i |D_i - P|
    + lambda_n * penalty_count(N)
    + lambda_c * penalty_center(i)
    + lambda_r * penalty_radius_range(i)
```

其中：
- `D_i`：第 `i` 個圓候選的直徑
- `P`：目標直徑
- `N`：候選圓總數
- `penalty_count(N)`：候選數過多或為 0 時的懲罰
- `penalty_center(i)`：候選圓心偏離預期位置時的懲罰
- `penalty_radius_range(i)`：超出可接受半徑範圍時的懲罰

若暫時沒有圓心先驗或半徑先驗，至少保留：

```text
score(theta) = min_i |D_i - P| + lambda_n * penalty_count(N)
```

## 6. 搜尋策略
不建議只做「從高至低掃描 `GradientThresholdValue`」。第一版可採用以下任一可實作方案：

### 方案 A：Grid Search
- 對離散參數做完整枚舉
- 對連續參數取少量候選值
- 優點：簡單直接，容易驗證
- 缺點：速度較慢

### 方案 B：Coarse-to-Fine Search
- 先用稀疏網格找出前幾名區域
- 再於局部範圍細搜
- 優點：比完整 grid search 快

### 方案 C：啟發式搜尋
- 先固定大多數參數
- 優先調 `GradientThresholdValue`、`MinPathLength`、`Sigma`
- 若找不到足夠候選，再放寬 `MaxErrorThreshold` 或關閉 `NFAValidation`

第一版建議採用方案 B，兼顧可實作性與速度。

## 7. 收斂與成功條件
不建議只用「找到唯一符合 `|D - P| < tau` 的圓」作為唯一收斂條件。較合理的成功條件為：

- 至少存在一個圓候選滿足 `|D - P| <= tau`
- 該候選的總評分最低
- 候選數量不超過可接受上限，例如 `N <= 3`
- 若有圓心先驗，圓心位置需落在允許範圍內

若有多個候選同時滿足條件，應依評分函數排序後選出最佳者，而不是直接視為失敗。

## 8. 預期輸出
- 最佳參數組：
  - 至少包含 `{GradientThresholdValue, AnchorThresholdValue, Sigma, MinPathLength, NFAValidation, MaxErrorThreshold}`
- 最佳候選圓：
  - `(x, y, r)`
- 評分資訊：
  - `best_score`
  - `candidate_count`
  - `diameter_error = |2r - P|`
- 狀態資訊：
  - `success / fail`
  - 失敗原因，例如：
    - `no_candidate`
    - `multiple_ambiguous_candidates`
    - `diameter_out_of_tolerance`

## 9. 實作建議
- 提供兩種模式：
  - 校準模式：搜尋最佳參數
  - 生產模式：直接套用已保存參數
- 將參數與評分結果儲存成 JSON，便於重複使用
- GUI 應支援：
  - 載入影像
  - 拉取 ROI
  - 顯示候選圓
  - 顯示最佳參數與評分
- 若遍歷後無解，應回傳可讀的失敗原因，而不是只回傳空結果

## 10. 非目標
以下內容不列為第一版必做項目：
- 亞像素級精修
- 多目標同時校準
- 自動學習每張影像的最佳搜尋範圍
- 對 OpenCV 原始碼進行修改
