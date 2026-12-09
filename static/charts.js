/**
 * Interactive Financial & Probability Cone Canvas Chart Engine for Stock_app.
 * Timeframe- and Step-Unit-Aware: supports daily and intraday (e.g. 1h) candles and cones.
 * Renders:
 *  1) Market OHLCV Chart with Overlaid Historical / Live Prediction Cones
 *  2) Point-in-Time Probability Cone vs. Realized Subsequent Price Trajectory
 */

(function () {
  function setupHiDPICanvas(canvas, logicalHeight) {
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.parentElement.getBoundingClientRect();
    const width = Math.max(320, rect.width - 24);
    const height = logicalHeight || parseInt(canvas.getAttribute("height") || "380", 10);
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
    canvas.style.width = width + "px";
    canvas.style.height = height + "px";
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, width, height };
  }

  function fmtPrice(v) {
    if (v === null || v === undefined || isNaN(v)) return "--";
    return "$" + Number(v).toFixed(2);
  }

  function fmtPctFromLog(r) {
    if (r === null || r === undefined || isNaN(r)) return "--";
    const pct = (Math.exp(Number(r)) - 1) * 100;
    return (pct >= 0 ? "+" : "") + pct.toFixed(2) + "%";
  }

  function getBarKey(b) {
    return (b && (b.timestamp || b.date)) || "";
  }

  function formatTimelineLabel(key) {
    if (!key) return "";
    const s = String(key);
    // Intraday timestamp: show MM-DD HH:mm
    if (s.includes("T") || (s.includes(" ") && s.includes(":"))) {
      const match = s.match(/(?:^\d{4}-)?(\d{2}-\d{2})[T ](\d{2}:\d{2})/);
      if (match) {
        return `${match[1]} ${match[2]}`;
      }
    }
    // Daily bar: show YYYY-MM-DD
    return s.slice(0, 10);
  }

  function drawBandPolygon(ctx, points, xFn, yLowFn, yHighFn, fillStyle, strokeStyle) {
    if (!points || points.length < 2) return;
    const highPts = [];
    const lowPts = [];
    let hasValidWidth = false;

    for (let i = 0; i < points.length; i++) {
      const x = xFn(points[i], i);
      const yHigh = yHighFn(points[i], i);
      const yLow = yLowFn(points[i], i);

      if (!Number.isFinite(x) || !Number.isFinite(yHigh) || !Number.isFinite(yLow)) {
        return; // Guard against NaN / non-finite coordinates; gracefully skip drawing this band
      }

      if (Math.abs(yHigh - yLow) > 1e-4) {
        hasValidWidth = true;
      }
      highPts.push({ x, y: yHigh });
      lowPts.push({ x, y: yLow });
    }

    // Skip collapsed 0-width lines
    if (!hasValidWidth) return;

    ctx.save();
    ctx.beginPath();
    for (let i = 0; i < highPts.length; i++) {
      const { x, y } = highPts[i];
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    for (let i = lowPts.length - 1; i >= 0; i--) {
      const { x, y } = lowPts[i];
      ctx.lineTo(x, y);
    }
    ctx.closePath();
    ctx.fillStyle = fillStyle;
    ctx.fill();
    if (strokeStyle) {
      ctx.strokeStyle = strokeStyle;
      ctx.lineWidth = 1;
      ctx.stroke();
    }
    ctx.restore();
  }

  /**
   * 1) Market Chart with Overlaid Prediction Probability Bands
   */
  function renderMarketOverlayChart(canvas, state) {
    if (!canvas) return;
    const { ctx, width, height } = setupHiDPICanvas(canvas, 400);
    const allBars = state.bars || [];
    const rangeLimit = state.rangeLimit || 180;
    const mode = state.chartMode || "candle";
    const activePred = state.activePrediction || null;
    const allPreds = state.allPredictions || [];
    const showAllCones = Boolean(state.showAllCones);

    ctx.clearRect(0, 0, width, height);

    if (!allBars.length) {
      ctx.fillStyle = "#94a3b8";
      ctx.font = "13px sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("No historical market bars loaded for this ticker.", width / 2, height / 2);
      return;
    }

    // Slice visible bars, ensuring active prediction's anchor date/timestamp is included if reasonable
    let startIdx = Math.max(0, allBars.length - rangeLimit);
    if (activePred && (activePred.anchor_timestamp || activePred.anchor_date)) {
      const anchorKey = activePred.anchor_timestamp || activePred.anchor_date;
      const aIdx = allBars.findIndex((b) => getBarKey(b) >= anchorKey);
      if (aIdx !== -1 && aIdx < startIdx) {
        startIdx = Math.max(0, aIdx - 25);
      }
    }
    const visBars = allBars.slice(startIdx);

    // Build unified timeline including any future projected dates/timestamps from cones
    const conesToDraw = showAllCones
      ? allPreds.slice(0, 12)
      : activePred
      ? [activePred]
      : [];

    // Timeline keys: keyed by timestamp || date so intraday bars on same date don't collide
    const timelineKeys = visBars.map(getBarKey);
    const keyToIndex = new Map();
    timelineKeys.forEach((k, idx) => keyToIndex.set(k, idx));

    conesToDraw.forEach((pred) => {
      const dCone = (pred.cone && pred.cone.daily_cone) || [];
      dCone.forEach((pt) => {
        const ptKey = getBarKey(pt);
        if (ptKey && ptKey > timelineKeys[timelineKeys.length - 1] && !keyToIndex.has(ptKey)) {
          keyToIndex.set(ptKey, timelineKeys.length);
          timelineKeys.push(ptKey);
        }
      });
    });

    const totalSlots = Math.max(1, timelineKeys.length);
    const pad = { top: 20, right: 68, bottom: 32, left: 14 };
    const plotW = width - pad.left - pad.right;
    const priceH = Math.round((height - pad.top - pad.bottom) * 0.8);
    const volTop = pad.top + priceH + 8;
    const volH = height - pad.top - pad.bottom - priceH - 8;

    // Determine Y price min/max across visible bars and visible cones
    let minP = Infinity;
    let maxP = -Infinity;
    let maxVol = 1;

    visBars.forEach((b) => {
      if (b.low < minP) minP = b.low;
      if (b.high > maxP) maxP = b.high;
      if ((b.volume || 0) > maxVol) maxVol = b.volume;
    });

    conesToDraw.forEach((pred) => {
      const dCone = (pred.cone && pred.cone.daily_cone) || [];
      dCone.forEach((pt) => {
        const ptKey = getBarKey(pt);
        if (!keyToIndex.has(ptKey)) return;
        const p = pt.prices || {};
        const lo = p.q05 || p.q10 || p.q50;
        const hi = p.q95 || p.q90 || p.q50;
        if (lo && lo < minP) minP = lo;
        if (hi && hi > maxP) maxP = hi;
      });
    });

    if (!isFinite(minP) || !isFinite(maxP)) {
      minP = 0;
      maxP = 100;
    }
    const pSpan = Math.max(1e-4, maxP - minP);
    minP -= pSpan * 0.06;
    maxP += pSpan * 0.06;

    const xForSlot = (slot) =>
      pad.left + ((slot + 0.5) / totalSlots) * plotW;
    const yForPrice = (p) => {
      if (p === null || p === undefined || isNaN(p) || !Number.isFinite(Number(p))) return NaN;
      return pad.top + (1 - (Number(p) - minP) / (maxP - minP)) * priceH;
    };

    // Draw horizontal price gridlines
    ctx.strokeStyle = "rgba(38, 51, 77, 0.45)";
    ctx.lineWidth = 1;
    ctx.fillStyle = "#94a3b8";
    ctx.font = "11px sans-serif";
    ctx.textAlign = "left";
    const gridSteps = 6;
    for (let i = 0; i <= gridSteps; i++) {
      const pVal = minP + (i / gridSteps) * (maxP - minP);
      const y = yForPrice(pVal);
      ctx.beginPath();
      ctx.moveTo(pad.left, y);
      ctx.lineTo(pad.left + plotW, y);
      ctx.stroke();
      ctx.fillText(fmtPrice(pVal), pad.left + plotW + 6, y + 4);
    }

    // Draw X-axis date / timestamp labels
    ctx.textAlign = "center";
    const labelCount = Math.min(6, totalSlots);
    const stepSlots = Math.max(1, Math.floor(totalSlots / labelCount));
    for (let s = 0; s < totalSlots; s += stepSlots) {
      const x = xForSlot(s);
      ctx.fillStyle = "#64748b";
      const lbl = formatTimelineLabel(timelineKeys[s]);
      ctx.fillText(lbl, x, height - 10);
    }

    // Draw probability cones (background layer before/around candles)
    conesToDraw.forEach((pred) => {
      const isSelected = activePred && pred.id === activePred.id;
      const dCone = ((pred.cone && pred.cone.daily_cone) || []).filter((pt) =>
        keyToIndex.has(getBarKey(pt))
      );
      if (dCone.length < 2) return;

      const xFn = (pt) => xForSlot(keyToIndex.get(getBarKey(pt)));

      // 90% Tail Band [5%-95%]
      const has90 = dCone.some((pt) => pt.prices && Number.isFinite(Number(pt.prices.q05)) && Number.isFinite(Number(pt.prices.q95)));
      if (has90) {
        drawBandPolygon(
          ctx,
          dCone,
          xFn,
          (pt) => yForPrice(pt.prices?.q05),
          (pt) => yForPrice(pt.prices?.q95),
          isSelected ? "rgba(168, 85, 247, 0.14)" : "rgba(168, 85, 247, 0.06)",
          null
        );
      }
      // 80% Standard Band [10%-90%]
      const has80 = dCone.some((pt) => pt.prices && Number.isFinite(Number(pt.prices.q10)) && Number.isFinite(Number(pt.prices.q90)));
      if (has80) {
        drawBandPolygon(
          ctx,
          dCone,
          xFn,
          (pt) => yForPrice(pt.prices?.q10),
          (pt) => yForPrice(pt.prices?.q90),
          isSelected ? "rgba(56, 189, 248, 0.20)" : "rgba(56, 189, 248, 0.09)",
          isSelected ? "rgba(56, 189, 248, 0.45)" : null
        );
      }
      // 50% Core Band [25%-75%]
      const has50 = dCone.some((pt) => pt.prices && Number.isFinite(Number(pt.prices.q25)) && Number.isFinite(Number(pt.prices.q75)));
      if (has50) {
        drawBandPolygon(
          ctx,
          dCone,
          xFn,
          (pt) => yForPrice(pt.prices?.q25),
          (pt) => yForPrice(pt.prices?.q75),
          isSelected ? "rgba(56, 189, 248, 0.36)" : "rgba(56, 189, 248, 0.15)",
          null
        );
      }

      // Anchor vertical marker
      const anchorKey = getBarKey(dCone[0]);
      const anchorSlot = keyToIndex.get(anchorKey);
      if (anchorSlot !== undefined) {
        const ax = xForSlot(anchorSlot);
        if (Number.isFinite(ax)) {
          ctx.save();
          ctx.strokeStyle = isSelected ? "#f59e0b" : "rgba(245, 158, 11, 0.45)";
          ctx.setLineDash([4, 4]);
          ctx.lineWidth = isSelected ? 1.5 : 1;
          ctx.beginPath();
          ctx.moveTo(ax, pad.top);
          ctx.lineTo(ax, pad.top + priceH);
          ctx.stroke();
          ctx.restore();
        }
      }

      // Median 50% trajectory line
      ctx.save();
      ctx.strokeStyle = isSelected ? "#38bdf8" : "rgba(56, 189, 248, 0.55)";
      ctx.lineWidth = isSelected ? 2.2 : 1.3;
      ctx.beginPath();
      let medStarted = false;
      dCone.forEach((pt) => {
        if (!pt.prices || !Number.isFinite(Number(pt.prices.q50))) return;
        const x = xFn(pt);
        const y = yForPrice(pt.prices.q50);
        if (!Number.isFinite(x) || !Number.isFinite(y)) return;
        if (!medStarted) {
          ctx.moveTo(x, y);
          medStarted = true;
        } else {
          ctx.lineTo(x, y);
        }
      });
      if (medStarted) ctx.stroke();
      ctx.restore();

      // Milestone dots on selected cone
      if (isSelected) {
        ctx.save();
        dCone.forEach((pt) => {
          if (pt.is_milestone || pt.step === 0) {
            if (!pt.prices || !Number.isFinite(Number(pt.prices.q50))) return;
            const x = xFn(pt);
            const y = yForPrice(pt.prices.q50);
            if (!Number.isFinite(x) || !Number.isFinite(y)) return;
            ctx.fillStyle = pt.step === 0 ? "#f59e0b" : "#38bdf8";
            ctx.beginPath();
            ctx.arc(x, y, 3.5, 0, Math.PI * 2);
            ctx.fill();
          }
        });
        ctx.restore();
      }
    });

    // Draw Market Bars (Candlesticks or Line) + Volume
    const candleW = Math.max(1.5, Math.min(9, (plotW / totalSlots) * 0.68));
    if (mode === "line") {
      ctx.save();
      ctx.strokeStyle = "#e2e8f0";
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      visBars.forEach((b, i) => {
        const slot = keyToIndex.get(getBarKey(b));
        const x = xForSlot(slot);
        const y = yForPrice(b.close);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
      ctx.restore();
    } else {
      visBars.forEach((b) => {
        const slot = keyToIndex.get(getBarKey(b));
        const x = xForSlot(slot);
        const isUp = b.close >= b.open;
        const color = isUp ? "#10b981" : "#f43f5e";

        // High-low wick
        ctx.strokeStyle = color;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(x, yForPrice(b.high));
        ctx.lineTo(x, yForPrice(b.low));
        ctx.stroke();

        // Open-close body
        const yOpen = yForPrice(b.open);
        const yClose = yForPrice(b.close);
        const topY = Math.min(yOpen, yClose);
        const bodyH = Math.max(1.5, Math.abs(yClose - yOpen));
        ctx.fillStyle = color;
        ctx.fillRect(x - candleW / 2, topY, candleW, bodyH);
      });
    }

    // Volume subplot
    visBars.forEach((b) => {
      const slot = keyToIndex.get(getBarKey(b));
      const x = xForSlot(slot);
      const isUp = b.close >= b.open;
      const vh = ((b.volume || 0) / maxVol) * volH;
      ctx.fillStyle = isUp ? "rgba(16, 185, 129, 0.32)" : "rgba(244, 63, 94, 0.32)";
      ctx.fillRect(x - candleW / 2, volTop + volH - vh, candleW, vh);
    });

    // Save layout metadata for interactive hover crosshair
    const visBarsByKey = new Map(visBars.map((b) => [getBarKey(b), b]));
    const activeConeByKey = new Map(
      ((activePred && activePred.cone && activePred.cone.daily_cone) || []).map((pt) => [
        getBarKey(pt),
        pt,
      ])
    );
    canvas._chartMeta = {
      timelineKeys,
      timelineDates: timelineKeys, // Alias for backward compatibility
      visBarsByKey,
      visBarsByDate: visBarsByKey, // Alias for backward compatibility
      activeConeByKey,
      activeConeByDate: activeConeByKey, // Alias for backward compatibility
      activePrediction: activePred,
      pad,
      plotW,
      priceH,
      totalSlots,
    };
  }

  /**
   * 2) Point-in-Time Probability Cone vs. Realized Price Trajectory Chart
   */
  function renderFocusedConeChart(canvas, pred, unitMode) {
    if (!canvas) return;
    const { ctx, width, height } = setupHiDPICanvas(canvas, 340);
    ctx.clearRect(0, 0, width, height);

    if (!pred || !pred.cone || !pred.cone.daily_cone || !pred.cone.daily_cone.length) {
      ctx.fillStyle = "#94a3b8";
      ctx.font = "13px sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(
        "Select a prediction from the right-hand side menu (or run a new prediction) to view its probability cone.",
        width / 2,
        height / 2
      );
      return;
    }

    const useReturn = unitMode === "return";
    const anchorClose = Number(pred.anchor_close || 1);
    const dailyCone = pred.cone.daily_cone;
    const ctxBars = pred.context_bars || [];
    const unit = pred.horizon_unit || pred.cone?.horizon_unit || "d";

    // Take up to 20 trading periods before anchor (rel_step < 0) + all cone steps (0..max_horizon)
    const preBars = ctxBars.filter((b) => b.rel_step < 0).slice(-20);
    const slots = [];

    preBars.forEach((b) => {
      const logRet = anchorClose > 0 && b.close > 0 ? Math.log(b.close / anchorClose) : 0;
      slots.push({
        step: b.rel_step,
        date: b.date,
        timestamp: b.timestamp || null,
        key: getBarKey(b),
        isCone: false,
        actualVal: useReturn ? (Math.exp(logRet) - 1) * 100 : b.close,
        actualHigh: useReturn ? (b.high / anchorClose - 1) * 100 : b.high,
        actualLow: useReturn ? (b.low / anchorClose - 1) * 100 : b.low,
      });
    });

    dailyCone.forEach((pt) => {
      const conv = (qKey) => {
        const val = useReturn ? pt.returns?.[qKey] : pt.prices?.[qKey];
        if (val === null || val === undefined || isNaN(val) || !Number.isFinite(Number(val))) {
          return NaN;
        }
        if (useReturn) {
          return (Math.exp(Number(val)) - 1) * 100;
        }
        return Number(val);
      };
      const hasAct = pt.actual_close !== null && pt.actual_close !== undefined && Number.isFinite(Number(pt.actual_close));
      slots.push({
        step: pt.step,
        date: pt.date,
        timestamp: pt.timestamp || null,
        key: getBarKey(pt),
        isCone: true,
        isMilestone: Boolean(pt.is_milestone),
        q05: conv("q05"),
        q10: conv("q10"),
        q25: conv("q25"),
        q50: conv("q50"),
        q75: conv("q75"),
        q90: conv("q90"),
        q95: conv("q95"),
        actualVal: hasAct
          ? useReturn
            ? (Number(pt.actual_close) / anchorClose - 1) * 100
            : Number(pt.actual_close)
          : null,
        actualHigh:
          hasAct && pt.actual_high !== null && pt.actual_high !== undefined && Number.isFinite(Number(pt.actual_high))
            ? useReturn
              ? (Number(pt.actual_high) / anchorClose - 1) * 100
              : Number(pt.actual_high)
            : null,
        actualLow:
          hasAct && pt.actual_low !== null && pt.actual_low !== undefined && Number.isFinite(Number(pt.actual_low))
            ? useReturn
              ? (Number(pt.actual_low) / anchorClose - 1) * 100
              : Number(pt.actual_low)
            : null,
      });
    });

    let minY = Infinity;
    let maxY = -Infinity;
    slots.forEach((s) => {
      if (s.actualVal !== null && s.actualVal !== undefined && Number.isFinite(s.actualVal)) {
        minY = Math.min(minY, s.actualLow !== null && Number.isFinite(s.actualLow) ? s.actualLow : s.actualVal);
        maxY = Math.max(maxY, s.actualHigh !== null && Number.isFinite(s.actualHigh) ? s.actualHigh : s.actualVal);
      }
      if (s.isCone) {
        [s.q05, s.q10, s.q25, s.q50, s.q75, s.q90, s.q95].forEach((qv) => {
          if (qv !== null && qv !== undefined && Number.isFinite(qv)) {
            minY = Math.min(minY, qv);
            maxY = Math.max(maxY, qv);
          }
        });
      }
    });

    if (!isFinite(minY) || !isFinite(maxY)) {
      minY = 0;
      maxY = 100;
    }
    const span = Math.max(1e-4, maxY - minY);
    minY -= span * 0.08;
    maxY += span * 0.08;

    const pad = { top: 24, right: 74, bottom: 34, left: 16 };
    const plotW = width - pad.left - pad.right;
    const plotH = height - pad.top - pad.bottom;
    const totalSlots = Math.max(1, slots.length);

    const xAt = (idx) => pad.left + ((idx + 0.5) / totalSlots) * plotW;
    const yAt = (val) => {
      if (val === null || val === undefined || isNaN(val) || !Number.isFinite(Number(val))) return NaN;
      return pad.top + (1 - (Number(val) - minY) / (maxY - minY)) * plotH;
    };

    // Gridlines
    ctx.strokeStyle = "rgba(38, 51, 77, 0.45)";
    ctx.lineWidth = 1;
    ctx.fillStyle = "#94a3b8";
    ctx.font = "11px sans-serif";
    ctx.textAlign = "left";
    for (let i = 0; i <= 5; i++) {
      const v = minY + (i / 5) * (maxY - minY);
      const y = yAt(v);
      ctx.beginPath();
      ctx.moveTo(pad.left, y);
      ctx.lineTo(pad.left + plotW, y);
      ctx.stroke();
      const lbl = useReturn ? (v >= 0 ? "+" : "") + v.toFixed(2) + "%" : fmtPrice(v);
      ctx.fillText(lbl, pad.left + plotW + 6, y + 4);
    }

    // Cone points with index in `slots`
    const coneIdxs = [];
    slots.forEach((s, i) => {
      if (s.isCone) coneIdxs.push({ s, i });
    });

    // Draw 90% Tail Band [5%-95%], 80% Std Band [10%-90%], 50% Core Band [25%-75%]
    const has90 = coneIdxs.some((item) => Number.isFinite(item.s.q05) && Number.isFinite(item.s.q95));
    if (has90) {
      drawBandPolygon(
        ctx,
        coneIdxs,
        (item) => xAt(item.i),
        (item) => yAt(item.s.q05),
        (item) => yAt(item.s.q95),
        "rgba(168, 85, 247, 0.16)",
        "rgba(168, 85, 247, 0.35)"
      );
    }
    const has80 = coneIdxs.some((item) => Number.isFinite(item.s.q10) && Number.isFinite(item.s.q90));
    if (has80) {
      drawBandPolygon(
        ctx,
        coneIdxs,
        (item) => xAt(item.i),
        (item) => yAt(item.s.q10),
        (item) => yAt(item.s.q90),
        "rgba(56, 189, 248, 0.22)",
        "rgba(56, 189, 248, 0.50)"
      );
    }
    const has50 = coneIdxs.some((item) => Number.isFinite(item.s.q25) && Number.isFinite(item.s.q75));
    if (has50) {
      drawBandPolygon(
        ctx,
        coneIdxs,
        (item) => xAt(item.i),
        (item) => yAt(item.s.q25),
        (item) => yAt(item.s.q75),
        "rgba(56, 189, 248, 0.38)",
        "rgba(56, 189, 248, 0.65)"
      );
    }

    // Anchor vertical marker (step == 0)
    const anchorIdx = slots.findIndex((s) => s.step === 0);
    if (anchorIdx !== -1) {
      const ax = xAt(anchorIdx);
      if (Number.isFinite(ax)) {
        ctx.save();
        ctx.strokeStyle = "#f59e0b";
        ctx.setLineDash([5, 4]);
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.moveTo(ax, pad.top);
        ctx.lineTo(ax, pad.top + plotH);
        ctx.stroke();
        ctx.fillStyle = "#f59e0b";
        ctx.font = "bold 11px sans-serif";
        ctx.textAlign = "center";
        const anchorLabel = formatTimelineLabel(slots[anchorIdx].key);
        ctx.fillText("Prediction Anchor (" + anchorLabel + ")", ax, pad.top - 7);
        ctx.restore();
      }
    }

    // Draw Median Forecast (50%) trajectory
    ctx.save();
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 2.4;
    ctx.setLineDash([6, 3]);
    ctx.beginPath();
    let q50Started = false;
    coneIdxs.forEach((item) => {
      if (!Number.isFinite(item.s.q50)) return;
      const x = xAt(item.i);
      const y = yAt(item.s.q50);
      if (!Number.isFinite(x) || !Number.isFinite(y)) return;
      if (!q50Started) {
        ctx.moveTo(x, y);
        q50Started = true;
      } else {
        ctx.lineTo(x, y);
      }
    });
    if (q50Started) ctx.stroke();
    ctx.restore();

    // Draw Actual Price trajectory (prior to prediction + realized after prediction)
    ctx.save();
    ctx.strokeStyle = "#10b981";
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    let started = false;
    slots.forEach((s, idx) => {
      if (s.actualVal === null || s.actualVal === undefined || !Number.isFinite(Number(s.actualVal))) return;
      const x = xAt(idx);
      const y = yAt(s.actualVal);
      if (!Number.isFinite(x) || !Number.isFinite(y)) return;
      if (!started) {
        ctx.moveTo(x, y);
        started = true;
      } else {
        ctx.lineTo(x, y);
      }
    });
    if (started) ctx.stroke();

    // Draw High-Low whiskers & dots on realized post-prediction bars
    slots.forEach((s, idx) => {
      const x = xAt(idx);
      if (s.isCone && s.isMilestone) {
        // Milestone marker on Median forecast
        if (Number.isFinite(s.q50)) {
          const y = yAt(s.q50);
          if (Number.isFinite(x) && Number.isFinite(y)) {
            ctx.fillStyle = "#38bdf8";
            ctx.beginPath();
            ctx.arc(x, y, 4, 0, Math.PI * 2);
            ctx.fill();
          }
        }
      }
      if (s.actualVal !== null && s.actualVal !== undefined && Number.isFinite(Number(s.actualVal)) && s.step >= 0) {
        if (s.actualHigh !== null && s.actualLow !== null && Number.isFinite(Number(s.actualHigh)) && Number.isFinite(Number(s.actualLow))) {
          const yHigh = yAt(s.actualHigh);
          const yLow = yAt(s.actualLow);
          if (Number.isFinite(x) && Number.isFinite(yHigh) && Number.isFinite(yLow)) {
            ctx.strokeStyle = "rgba(16, 185, 129, 0.45)";
            ctx.lineWidth = 1.2;
            ctx.beginPath();
            ctx.moveTo(x, yHigh);
            ctx.lineTo(x, yLow);
            ctx.stroke();
          }
        }
        const yAct = yAt(s.actualVal);
        if (Number.isFinite(x) && Number.isFinite(yAct)) {
          ctx.fillStyle = s.step === 0 ? "#f59e0b" : "#10b981";
          ctx.beginPath();
          ctx.arc(x, yAct, s.isMilestone ? 4.2 : 2.8, 0, Math.PI * 2);
          ctx.fill();
        }
      }
    });
    ctx.restore();

    // X-axis step / milestone labels (step unit-aware: unit = 'd' or 'h')
    ctx.fillStyle = "#94a3b8";
    ctx.font = "11px sans-serif";
    ctx.textAlign = "center";
    slots.forEach((s, idx) => {
      if (s.step === 0 || s.isMilestone || s.step === -15 || s.step === -5) {
        let lbl = "";
        if (s.step === 0) {
          lbl = s.isMilestone ? "T+0 (Close)" : "T=0";
        } else if (s.step > 0) {
          lbl = "T+" + s.step + unit;
        } else {
          lbl = "T" + s.step + unit;
        }
        ctx.fillText(lbl, xAt(idx), height - 10);
      }
    });
    canvas._coneMeta = {
      slots,
      pad,
      plotW,
      plotH,
      totalSlots,
      useReturn,
      unit,
    };
  }

  function ensureTooltipEl(canvas) {
    let tip = canvas.parentElement.querySelector(".chart-hover-tooltip");
    if (!tip) {
      tip = document.createElement("div");
      tip.className = "chart-hover-tooltip hidden";
      tip.style.cssText =
        "position:absolute;top:14px;left:22px;background:rgba(15,23,42,0.92);border:1px solid #26334d;padding:6px 10px;border-radius:6px;font-size:11.5px;color:#f1f5f9;pointer-events:none;z-index:10;";
      canvas.parentElement.appendChild(tip);
    }
    return tip;
  }

  function bindEquityCanvasHover(eqCanvas) {
    if (!eqCanvas || eqCanvas._hoverBound) return;
    eqCanvas._hoverBound = true;
    eqCanvas.addEventListener("mousemove", (e) => {
      const meta = eqCanvas._equityMeta;
      const tip = ensureTooltipEl(eqCanvas);
      if (!meta || !meta.maxPoints || !meta.seriesList.length) return;
      const rect = eqCanvas.getBoundingClientRect();
      const relX = e.clientX - rect.left - meta.pad.left;
      const idx = Math.round((relX / meta.plotW) * Math.max(1, meta.maxPoints - 1));
      if (idx < 0 || idx >= meta.maxPoints) {
        tip.classList.add("hidden");
        return;
      }
      const dStr = formatTimelineLabel(meta.dates[idx] || `Day ${idx}`);
      const parts = [`<strong>${dStr}</strong>`];
      meta.seriesList.forEach((s) => {
        const val = s.navs[idx];
        if (val !== undefined && Number.isFinite(val)) {
          const pct = (val - 1.0) * 100;
          const sign = pct >= 0 ? "+" : "";
          parts.push(`<span style="color:${s.color}">${s.name}: ${val.toFixed(3)} (${sign}${pct.toFixed(2)}%)</span>`);
        }
      });
      if (meta.drawdownPct && meta.drawdownPct[idx] !== undefined && Number.isFinite(meta.drawdownPct[idx])) {
        parts.push(`<span style="color:#f43f5e">DD: ${meta.drawdownPct[idx].toFixed(2)}%</span>`);
      }
      tip.innerHTML = parts.join(" &nbsp;•&nbsp; ");
      tip.classList.remove("hidden");
    });
    eqCanvas.addEventListener("mouseleave", () => {
      ensureTooltipEl(eqCanvas).classList.add("hidden");
    });
  }

  function bindHoverTooltips() {
    const mCanvas = document.getElementById("marketChartCanvas");
    if (mCanvas && !mCanvas._hoverBound) {
      mCanvas._hoverBound = true;
      mCanvas.addEventListener("mousemove", (e) => {
        const meta = mCanvas._chartMeta;
        const tip = ensureTooltipEl(mCanvas);
        if (!meta || !meta.timelineKeys || !meta.timelineKeys.length) return;
        const rect = mCanvas.getBoundingClientRect();
        const relX = e.clientX - rect.left - meta.pad.left;
        const idx = Math.floor((relX / meta.plotW) * meta.totalSlots);
        if (idx < 0 || idx >= meta.totalSlots) {
          tip.classList.add("hidden");
          return;
        }
        const key = meta.timelineKeys[idx];
        const b = (meta.visBarsByKey || meta.visBarsByDate)?.get(key);
        const c = (meta.activeConeByKey || meta.activeConeByDate)?.get(key);
        const parts = [`<strong>${formatTimelineLabel(key)}</strong>`];
        if (b) {
          parts.push(
            `O: ${fmtPrice(b.open)} H: ${fmtPrice(b.high)} L: ${fmtPrice(b.low)} <strong>C: ${fmtPrice(b.close)}</strong>`
          );
        }
        if (c && c.prices) {
          const unit = meta.activePrediction?.horizon_unit || meta.activePrediction?.cone?.horizon_unit || "d";
          parts.push(
            `<span style="color:#38bdf8">Cone T+${c.step}${unit} Med: ${fmtPrice(c.prices.q50)}</span> | 50%: [${fmtPrice(c.prices.q25)}–${fmtPrice(c.prices.q75)}] | 80%: [${fmtPrice(c.prices.q10)}–${fmtPrice(c.prices.q90)}]`
          );
        }
        tip.innerHTML = parts.join(" &nbsp;•&nbsp; ");
        tip.classList.remove("hidden");
      });
      mCanvas.addEventListener("mouseleave", () => {
        ensureTooltipEl(mCanvas).classList.add("hidden");
      });
    }

    const cCanvas = document.getElementById("coneChartCanvas");
    if (cCanvas && !cCanvas._hoverBound) {
      cCanvas._hoverBound = true;
      cCanvas.addEventListener("mousemove", (e) => {
        const meta = cCanvas._coneMeta;
        const tip = ensureTooltipEl(cCanvas);
        if (!meta || !meta.slots.length) return;
        const rect = cCanvas.getBoundingClientRect();
        const relX = e.clientX - rect.left - meta.pad.left;
        const idx = Math.floor((relX / meta.plotW) * meta.totalSlots);
        if (idx < 0 || idx >= meta.totalSlots) {
          tip.classList.add("hidden");
          return;
        }
        const s = meta.slots[idx];
        const fmtV = (v) =>
          v === null || v === undefined
            ? "--"
            : meta.useReturn
            ? (v >= 0 ? "+" : "") + Number(v).toFixed(2) + "%"
            : fmtPrice(v);
        const unit = meta.unit || "d";
        let stepLbl = "";
        if (s.step === 0) {
          stepLbl = s.isMilestone ? "T+0 (Close)" : "T=0 (Anchor)";
        } else if (s.step > 0) {
          stepLbl = `T+${s.step}${unit}`;
        } else {
          stepLbl = `T${s.step}${unit}`;
        }
        const timeLbl = formatTimelineLabel(s.key || s.date);
        const parts = [`<strong>${timeLbl} (${stepLbl})</strong>`];
        if (s.actualVal !== null && s.actualVal !== undefined) {
          parts.push(`<span style="color:#10b981">Actual: ${fmtV(s.actualVal)}</span>`);
        }
        if (s.isCone) {
          parts.push(
            `<span style="color:#38bdf8">Pred Med (50%): ${fmtV(s.q50)}</span> | 50% Core: [${fmtV(s.q25)}–${fmtV(s.q75)}] | 80% Band: [${fmtV(s.q10)}–${fmtV(s.q90)}]`
          );
        }
        tip.innerHTML = parts.join(" &nbsp;•&nbsp; ");
        tip.classList.remove("hidden");
      });
      cCanvas.addEventListener("mouseleave", () => {
        ensureTooltipEl(cCanvas).classList.add("hidden");
      });
    }

    const eqCanvas = document.getElementById("ensembleEquityCanvas");
    if (eqCanvas) bindEquityCanvasHover(eqCanvas);
  }

  /**
   * 3) Universal Model & Ensemble Cumulative NAV + Underwater Drawdown Chart
   */
  function renderEquityCurveChart(canvas, equityCurves, options = {}) {
    if (!canvas) return;
    const showDrawdown = options.showDrawdown !== false;
    const defaultHeight = showDrawdown ? 345 : 295;
    const { ctx, width, height } = setupHiDPICanvas(canvas, options.height || defaultHeight);

    ctx.clearRect(0, 0, width, height);

    if (!equityCurves) {
      ctx.fillStyle = "#94a3b8";
      ctx.font = "13px sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(
        options.emptyMessage || "No backtest performance curve stored yet. Click '▶ Test This Model' to generate.",
        width / 2,
        height / 2
      );
      return;
    }

    // Unwrap legacy { primary: {...}, per_horizon: {...} } wrapper if needed
    const rootCurves = equityCurves.primary && !equityCurves.portfolio_nav && !equityCurves.ensemble_nav
      ? { ...equityCurves.primary, per_horizon: equityCurves.per_horizon }
      : equityCurves;

    const perH = rootCurves.per_horizon || equityCurves.per_horizon || null;
    const reqH = options.horizon && perH && perH[options.horizon] ? options.horizon : null;
    const activeH = reqH || rootCurves.horizon || (perH ? (perH["2d"] ? "2d" : Object.keys(perH)[0]) : "2d");
    const topKKey = options.topK === "top10" ? "top10" : "top5";
    const hBlock = perH && activeH && perH[activeH] ? perH[activeH] : null;
    const tranche = hBlock && hBlock[topKKey] ? hBlock[topKKey] : null;

    const seriesList = [];
    let dates = [];

    function addSeries(id, name, color, dataObj, isDashed = false, lineWidth = 2, dashPattern = null) {
      if (!dataObj) return;
      const navs = dataObj.portfolio_nav || dataObj.nav || (Array.isArray(dataObj) ? dataObj : null);
      if (!navs || !navs.length) return;
      if (seriesList.some((s) => s.id === id)) return;
      const candDates = dataObj.curve_dates || dataObj.dates;
      if (Array.isArray(candDates) && candDates.length > dates.length) {
        dates = candDates;
      }
      seriesList.push({
        id,
        name,
        color,
        navs: navs.map(Number),
        isDashed,
        dashPattern: dashPattern || (isDashed ? [5, 4] : null),
        lineWidth,
        actual_return: dataObj.actual_return,
        excess_return: dataObj.excess_return,
        sharpe: dataObj.sharpe,
        max_drawdown: dataObj.max_drawdown,
      });
    }

    if (hBlock && Array.isArray(hBlock.curve_dates) && hBlock.curve_dates.length) {
      dates = hBlock.curve_dates;
    } else if (Array.isArray(rootCurves.curve_dates) && rootCurves.curve_dates.length) {
      dates = rootCurves.curve_dates;
    } else if (Array.isArray(rootCurves.dates) && rootCurves.dates.length) {
      dates = rootCurves.dates;
    }

    const hasModeComparison =
      (tranche && Array.isArray(tranche.single_screen_nav) && tranche.single_screen_nav.length && Array.isArray(tranche.multi_pass_nav) && tranche.multi_pass_nav.length) ||
      (rootCurves.single_screen_blend && rootCurves.multi_pass_blend && (!reqH || activeH === rootCurves.horizon));

    const isEnsemblePayload = Boolean(
      rootCurves.ensemble_blend || rootCurves.optimized || rootCurves.ensemble || rootCurves.ensemble_nav
    );

    if (hasModeComparison) {
      const mpLabel = rootCurves.multi_pass_blend?.label || "Multi-Pass Consensus";
      const ssLabel = rootCurves.single_screen_blend?.label || "Single Screen (1-Pass)";
      const mpNav = (tranche && tranche.multi_pass_nav && tranche.multi_pass_nav.length)
        ? { portfolio_nav: tranche.multi_pass_nav, dates }
        : rootCurves.multi_pass_blend;
      const ssNav = (tranche && tranche.single_screen_nav && tranche.single_screen_nav.length)
        ? { portfolio_nav: tranche.single_screen_nav, dates }
        : rootCurves.single_screen_blend;
      addSeries("multi_pass", mpLabel, "#10b981", mpNav, false, 2.6);
      addSeries("single_screen", ssLabel, "#38bdf8", ssNav, false, 2.0);
    } else if (isEnsemblePayload) {
      const ensData = tranche && tranche.portfolio_nav && tranche.portfolio_nav.length
        ? { ...tranche, dates }
        : (rootCurves.ensemble_blend || rootCurves.optimized || rootCurves.ensemble || {
            portfolio_nav: rootCurves.ensemble_nav,
            benchmark_nav: rootCurves.benchmark_nav,
            dates,
          });
      const trSuffix = reqH || options.topK ? ` (${activeH} ${topKKey === "top10" ? "Top-10" : "Top-5"})` : "";
      addSeries("ensemble", (options.ensembleLabel || "Auto-Optimized Blend") + trSuffix, "#10b981", ensData, false, 2.5);

      if (tranche && Array.isArray(tranche.equal_nav) && tranche.equal_nav.length) {
        addSeries("equal", "Equal-Weight Blend", "#f59e0b", { portfolio_nav: tranche.equal_nav, dates }, false, 1.8);
      } else if (!reqH && (rootCurves.equal_weight || rootCurves.equal || rootCurves.equal_nav)) {
        const eqData = rootCurves.equal_weight || rootCurves.equal || {
          portfolio_nav: rootCurves.equal_nav,
          dates,
        };
        addSeries("equal", "Equal-Weight Blend", "#f59e0b", eqData, false, 1.8);
      }
    } else if (tranche && Array.isArray(tranche.portfolio_nav) && tranche.portfolio_nav.length) {
      const lbl = options.primaryLabel || `Portfolio (${activeH} ${topKKey === "top10" ? "Top-10" : "Top-5"})`;
      addSeries("portfolio", lbl, "#10b981", { ...tranche, dates }, false, 2.4);
    } else if (rootCurves.portfolio_nav && rootCurves.portfolio_nav.length) {
      addSeries("portfolio", options.primaryLabel || options.ensembleLabel || `Portfolio (${activeH})`, "#10b981", rootCurves, false, 2.4);
    }

    if (rootCurves.oos_walk_forward || rootCurves.purged_oos || rootCurves.oos) {
      addSeries("oos", "Purged OOS Walk-Forward", "#06b6d4", rootCurves.oos_walk_forward || rootCurves.purged_oos || rootCurves.oos, false, 1.8);
    }

    // Primary Benchmark: SPY
    const spyNavArr =
      (tranche && ((tranche.spy_nav && tranche.spy_nav.length && tranche.spy_nav) || tranche.benchmark_nav)) ||
      (rootCurves.spy_nav && rootCurves.spy_nav.length ? rootCurves.spy_nav : null) ||
      rootCurves.ensemble_blend?.benchmark_nav ||
      rootCurves.benchmark_nav ||
      (rootCurves.benchmark || rootCurves.spy)?.portfolio_nav;
    if (spyNavArr && spyNavArr.length) {
      addSeries("benchmark", "SPY Benchmark", "#94a3b8", { portfolio_nav: spyNavArr, dates }, true, 1.4, [5, 4]);
    }

    // Optional Long-Only baseline comparison overlay (when running Long/Short or Short-Only)
    const loNavArr =
      (tranche && Array.isArray(tranche.long_only_nav) && tranche.long_only_nav.length ? tranche.long_only_nav : null) ||
      (rootCurves.long_only_baseline && Array.isArray(rootCurves.long_only_baseline.portfolio_nav) && rootCurves.long_only_baseline.portfolio_nav.length
        ? rootCurves.long_only_baseline.portfolio_nav
        : null);
    if (loNavArr && loNavArr.length) {
      const loLabel = rootCurves.long_only_baseline?.label || "Long-Only Baseline";
      addSeries("long_only_baseline", loLabel, "#f59e0b", { portfolio_nav: loNavArr, dates }, true, 1.8, [6, 3]);
    }

    // Secondary Reference: Sampled Universe Equal-Weight (if distinct from SPY)
    const univNavArr = (tranche && tranche.universe_nav) || rootCurves.universe_nav;
    if (options.showUniverse !== false && Array.isArray(univNavArr) && univNavArr.length) {
      const differsFromSpy =
        !spyNavArr ||
        univNavArr.length !== spyNavArr.length ||
        Math.abs(Number(univNavArr[univNavArr.length - 1]) - Number(spyNavArr[spyNavArr.length - 1])) > 1e-4;
      if (differsFromSpy) {
        addSeries("universe_ew", "Universe EW", "#64748b", { portfolio_nav: univNavArr, dates }, true, 1.15, [2, 3]);
      }
    }

    if (!seriesList.length) {
      const keys = Object.keys(rootCurves);
      const targetKey = keys.includes("2d") ? "2d" : keys.includes("overall") ? "overall" : keys[0];
      const targetData = rootCurves[targetKey];
      if (targetData && typeof targetData === "object") {
        addSeries("portfolio", `Backtest (${targetKey})`, "#10b981", targetData, false, 2.2);
        if (targetData.benchmark_nav) {
          addSeries("benchmark", "SPY Benchmark", "#94a3b8", { portfolio_nav: targetData.benchmark_nav, dates: targetData.dates }, true, 1.3);
        }
      }
    }

    const constMap = rootCurves.constituents || rootCurves.members;
    if (options.showConstituents !== false && constMap && typeof constMap === "object" && (!reqH || activeH === rootCurves.horizon)) {
      const colors = ["#a855f7", "#ec4899", "#3b82f6", "#14b8a6", "#f97316"];
      let cIdx = 0;
      for (const [cId, cData] of Object.entries(constMap)) {
        if (seriesList.length < 7) {
          const shortName = (cData.name || cId).length > 18 ? (cData.name || cId).slice(0, 18) + "…" : (cData.name || cId);
          addSeries(cId, shortName, colors[cIdx % colors.length], cData, false, 1.2);
          cIdx++;
        }
      }
    }

    if (!seriesList.length || !seriesList[0].navs.length) {
      ctx.fillStyle = "#94a3b8";
      ctx.font = "13px sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("Cumulative equity series is empty or pending evaluation.", width / 2, height / 2);
      return;
    }

    const maxPoints = Math.max(...seriesList.map((s) => s.navs.length));
    if (!dates.length) {
      dates = Array.from({ length: maxPoints }, (_, i) => `T+${i}`);
    }

    // Compute underwater drawdown (%) for primary series
    const prim = seriesList[0];
    let drawdownPct = [];
    const rawDd = (tranche && tranche.drawdown_curve) || (!reqH ? rootCurves.drawdown_curve : null);
    if (Array.isArray(rawDd) && rawDd.length === prim.navs.length && !hasModeComparison) {
      drawdownPct = rawDd.map((v) => -Math.abs(Number(v) || 0) * 100);
    } else {
      let peak = -Infinity;
      drawdownPct = prim.navs.map((v) => {
        const val = Number.isFinite(v) ? v : 1.0;
        if (val > peak) peak = val;
        return peak > 0 ? ((val - peak) / peak) * 100 : 0;
      });
    }

    let minNav = 0.985;
    let maxNav = 1.015;
    seriesList.forEach((s) => {
      s.navs.forEach((v) => {
        if (Number.isFinite(v)) {
          if (v < minNav) minNav = v;
          if (v > maxNav) maxNav = v;
        }
      });
    });

    const navRange = maxNav - minNav || 0.08;
    minNav = Math.max(0, minNav - navRange * 0.08);
    maxNav = maxNav + navRange * 0.08;

    const pad = { top: 42, right: 82, bottom: 28, left: 20 };
    const plotW = Math.max(10, width - pad.left - pad.right);
    const totalPlotH = Math.max(40, height - pad.top - pad.bottom);
    const ddGap = showDrawdown ? 16 : 0;
    const ddH = showDrawdown ? Math.max(46, Math.round(totalPlotH * 0.23)) : 0;
    const navH = Math.max(40, totalPlotH - ddH - ddGap);
    const navTop = pad.top;
    const ddTop = navTop + navH + ddGap;

    const xFn = (idx) => pad.left + (idx / Math.max(1, maxPoints - 1)) * plotW;
    const yFn = (nav) => navTop + navH - ((nav - minNav) / (maxNav - minNav)) * navH;

    // NAV horizontal gridlines & right-axis labels
    ctx.strokeStyle = "rgba(255, 255, 255, 0.06)";
    ctx.lineWidth = 1;
    const yTicks = 4;
    for (let t = 0; t <= yTicks; t++) {
      const navTick = minNav + (t / yTicks) * (maxNav - minNav);
      const y = yFn(navTick);
      ctx.beginPath();
      ctx.moveTo(pad.left, y);
      ctx.lineTo(pad.left + plotW, y);
      ctx.stroke();

      ctx.fillStyle = "#64748b";
      ctx.font = "10px monospace";
      ctx.textAlign = "left";
      const pctFrom1 = (navTick - 1.0) * 100;
      const pctStr = (pctFrom1 >= 0 ? "+" : "") + pctFrom1.toFixed(1) + "%";
      ctx.fillText(`${navTick.toFixed(2)} (${pctStr})`, pad.left + plotW + 6, y + 3);
    }

    // 1.00 (0.0%) baseline
    const baselineY = Math.min(navTop + navH, Math.max(navTop, yFn(1.0)));
    if (yFn(1.0) >= navTop && yFn(1.0) <= navTop + navH) {
      ctx.save();
      ctx.setLineDash([4, 4]);
      ctx.strokeStyle = "rgba(255, 255, 255, 0.32)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(pad.left, baselineY);
      ctx.lineTo(pad.left + plotW, baselineY);
      ctx.stroke();
      ctx.restore();
    }

    // Primary NAV fill gradient
    if (prim && prim.navs.length > 1) {
      ctx.save();
      const grad = ctx.createLinearGradient(0, navTop, 0, navTop + navH);
      grad.addColorStop(0, "rgba(16, 185, 129, 0.18)");
      grad.addColorStop(1, "rgba(16, 185, 129, 0.01)");
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.moveTo(xFn(0), baselineY);
      for (let i = 0; i < prim.navs.length; i++) {
        ctx.lineTo(xFn(i), yFn(prim.navs[i]));
      }
      ctx.lineTo(xFn(prim.navs.length - 1), baselineY);
      ctx.closePath();
      ctx.fill();
      ctx.restore();
    }

    // Draw all NAV curves (benchmarks/constituents first, primary on top)
    [...seriesList].reverse().forEach((s) => {
      ctx.save();
      ctx.strokeStyle = s.color;
      ctx.lineWidth = s.lineWidth || 2;
      if (s.dashPattern) {
        ctx.setLineDash(s.dashPattern);
      }
      ctx.beginPath();
      for (let i = 0; i < s.navs.length; i++) {
        const x = xFn(i);
        const y = yFn(s.navs[i]);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
      ctx.restore();
    });

    // Underwater Drawdown Sub-Pane
    if (showDrawdown && drawdownPct.length > 1) {
      const minDd = Math.min(-3.0, ...drawdownPct.filter(Number.isFinite)) * 1.12;
      const yDdFn = (ddVal) => ddTop + (Math.abs(ddVal) / Math.abs(minDd)) * ddH;

      // Sub-pane frame & 0% ceiling
      ctx.strokeStyle = "rgba(244, 63, 94, 0.25)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(pad.left, ddTop);
      ctx.lineTo(pad.left + plotW, ddTop);
      ctx.stroke();

      ctx.strokeStyle = "rgba(255, 255, 255, 0.05)";
      ctx.beginPath();
      ctx.moveTo(pad.left, ddTop + ddH);
      ctx.lineTo(pad.left + plotW, ddTop + ddH);
      ctx.stroke();

      ctx.fillStyle = "#64748b";
      ctx.font = "9.5px sans-serif";
      ctx.textAlign = "left";
      ctx.fillText("Underwater Drawdown", pad.left + 2, ddTop - 4);

      ctx.font = "10px monospace";
      ctx.fillText("0.0%", pad.left + plotW + 6, ddTop + 4);
      ctx.fillStyle = "#f43f5e";
      ctx.fillText(`${minDd.toFixed(1)}%`, pad.left + plotW + 6, ddTop + ddH + 2);

      // Shaded red underwater area
      ctx.save();
      const ddGrad = ctx.createLinearGradient(0, ddTop, 0, ddTop + ddH);
      ddGrad.addColorStop(0, "rgba(244, 63, 94, 0.10)");
      ddGrad.addColorStop(1, "rgba(244, 63, 94, 0.32)");
      ctx.fillStyle = ddGrad;
      ctx.beginPath();
      ctx.moveTo(xFn(0), ddTop);
      for (let i = 0; i < drawdownPct.length; i++) {
        ctx.lineTo(xFn(i), yDdFn(drawdownPct[i]));
      }
      ctx.lineTo(xFn(drawdownPct.length - 1), ddTop);
      ctx.closePath();
      ctx.fill();

      ctx.strokeStyle = "#f43f5e";
      ctx.lineWidth = 1.35;
      ctx.beginPath();
      for (let i = 0; i < drawdownPct.length; i++) {
        const x = xFn(i);
        const y = yDdFn(drawdownPct[i]);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
      ctx.restore();
    }

    // X-axis Dates
    ctx.fillStyle = "#64748b";
    ctx.font = "10.5px sans-serif";
    ctx.textAlign = "center";
    const xLabelCount = Math.min(6, maxPoints);
    for (let l = 0; l < xLabelCount; l++) {
      const idx = xLabelCount === 1 ? 0 : Math.round((l / (xLabelCount - 1)) * (maxPoints - 1));
      const x = xFn(idx);
      const dStr = formatTimelineLabel(dates[idx] || "");
      ctx.fillText(dStr, x, height - 8);
    }

    // Top Legend (wrapping onto 2nd row if wide)
    let legendX = pad.left;
    let legendY = 16;
    ctx.font = "11px sans-serif";
    seriesList.forEach((s) => {
      const endNav = s.navs[s.navs.length - 1];
      const pct = (endNav - 1.0) * 100;
      const retStr = Number.isFinite(pct) ? `${pct >= 0 ? "+" : ""}${pct.toFixed(1)}%` : "";
      const text = `${s.name} (${retStr})`;
      const itemW = ctx.measureText(text).width + 34;
      if (legendX + itemW > width - 12 && legendX > pad.left) {
        legendX = pad.left;
        legendY += 15;
      }
      ctx.fillStyle = s.color;
      ctx.fillRect(legendX, legendY - 5, 12, 3.5);
      ctx.fillStyle = "#e2e8f0";
      ctx.textAlign = "left";
      ctx.fillText(text, legendX + 16, legendY);
      legendX += itemW;
    });

    canvas._equityMeta = {
      pad,
      plotW,
      plotH: navH,
      maxPoints,
      dates,
      seriesList,
      drawdownPct,
      xFn,
      yFn,
    };
    bindEquityCanvasHover(canvas);
  }

  window.StockAppCharts = {
    renderMarketOverlayChart: function (canvas, state) {
      renderMarketOverlayChart(canvas, state);
      bindHoverTooltips();
    },
    renderFocusedConeChart: function (canvas, pred, unitMode) {
      renderFocusedConeChart(canvas, pred, unitMode);
      bindHoverTooltips();
    },
    renderEquityCurveChart: function (canvas, equityCurves, options) {
      renderEquityCurveChart(canvas, equityCurves, options);
      bindHoverTooltips();
    },
    fmtPrice,
    fmtPctFromLog,
    formatTimelineLabel,
  };
})();
