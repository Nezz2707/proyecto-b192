(function () {
  "use strict";

  function escapeHtml(text) {
    if (text === null || text === undefined) return "";
    return String(text)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#039;");
  }

  function fillForm(form, data) {
    if (!form || !data) return;
    Object.keys(data).forEach(function (key) {
      var el = form.elements[key];
      if (el) {
        el.value = data[key];
      }
    });
  }

  var formInd = document.getElementById("form-individual");
  if (formInd) {
    var btnRiesgo = document.getElementById("btn-ej-riesgo");
    var btnEstable = document.getElementById("btn-ej-estable");
    var btnReset = document.getElementById("btn-reset");
    var boxInd = document.getElementById("resultado-individual");
    var loadingInd = document.getElementById("ind-loading");
    var btnPred = document.getElementById("btn-predecir");

    if (btnRiesgo) {
      btnRiesgo.addEventListener("click", function () {
        if (window.B192_EJEMPLOS && window.B192_EJEMPLOS.riesgo_alto) {
          fillForm(formInd, window.B192_EJEMPLOS.riesgo_alto);
        }
      });
    }
    if (btnEstable) {
      btnEstable.addEventListener("click", function () {
        if (window.B192_EJEMPLOS && window.B192_EJEMPLOS.estable) {
          fillForm(formInd, window.B192_EJEMPLOS.estable);
        }
      });
    }
    if (btnReset) {
      btnReset.addEventListener("click", function () {
        if (window.B192_DEFAULTS) {
          fillForm(formInd, window.B192_DEFAULTS);
        }
        boxInd.innerHTML =
          '<h3>Resultado de la predicción</h3><p class="muted">Valores restablecidos. Presione <strong>Evaluar riesgo a 7 días</strong>.</p>';
      });
    }

    formInd.addEventListener("submit", async function (e) {
      e.preventDefault();
      if (!formInd.reportValidity()) {
        return;
      }
      var fd = new FormData(formInd);
      var payload = Object.fromEntries(fd.entries());

      btnPred.disabled = true;
      loadingInd.classList.remove("hidden");
      try {
        var res = await fetch("/api/predecir", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        var data = await res.json();
        if (!res.ok || !data.ok) {
          boxInd.innerHTML =
            '<h3>Error de validación</h3><div class="alert alert-danger">' +
            escapeHtml(data.error || "No fue posible procesar la solicitud.") +
            "</div>";
          return;
        }
        var isRisk = data.quiebre_stock_7d === 1;
        var alertCls = isRisk ? "alert-danger" : "alert-success";
        var badgeCls = isRisk ? "diag-risk" : "diag-ok";
        var d = data.derivadas || {};
        boxInd.innerHTML =
          '<h3>Resultado de la predicción</h3>' +
          '<div class="alert ' + alertCls + '">' +
          '<span class="diag-badge ' + badgeCls + '">' + escapeHtml(data.etiqueta) + "</span>" +
          "<p><strong>Horizonte:</strong> Próximos " + escapeHtml(data.horizonte_dias) + " días</p>" +
          "<p><strong>Registro:</strong> " + escapeHtml(data.identificador.id_registro) +
          " · <strong>SKU:</strong> " + escapeHtml(data.identificador.id_producto) +
          " · <strong>Bodega:</strong> " + escapeHtml(data.identificador.bodega) +
          " · <strong>Corte:</strong> " + escapeHtml(data.identificador.fecha_corte) + "</p>" +
          "<p><strong>Modelo:</strong> " + escapeHtml(data.modelo) + " (" + escapeHtml(data.version) + ")</p>" +
          "</div>" +
          '<div class="mt-1">' +
          "<strong>Indicadores derivados calculados:</strong>" +
          '<ul class="clean-list">' +
          "<li>Cobertura estimada: <code>" + escapeHtml(d.cobertura_dias) + "</code> días</li>" +
          "<li>Razón stock / mínimo: <code>" + escapeHtml(d.ratio_stock_minimo) + "</code></li>" +
          "<li>Tendencia ventas (7d / 30d): <code>" + escapeHtml(d.tendencia_ventas_7d) + "</code></li>" +
          "<li>Tasa merma 30d: <code>" + escapeHtml(d.tasa_merma_30d) + "</code></li>" +
          "<li>Presión reposición: <code>" + escapeHtml(d.presion_reposicion) + "</code></li>" +
          "<li>Mes del corte: <code>" + escapeHtml(d.mes) + "</code></li>" +
          "</ul>" +
          '<p class="muted"><small>' + escapeHtml(data.nota) + "</small></p>" +
          "</div>";
      } catch (_err) {
        boxInd.innerHTML =
          '<h3>Error de conexión</h3><div class="alert alert-danger">No se pudo comunicar con el servidor de inferencia.</div>';
      } finally {
        btnPred.disabled = false;
        loadingInd.classList.add("hidden");
      }
    });
  }

  var formLote = document.getElementById("form-lote");
  if (formLote) {
    var fileInput = document.getElementById("archivo-csv");
    var btnLote = document.getElementById("btn-lote");
    var loadingLote = document.getElementById("lote-loading");
    var feedbackLote = document.getElementById("lote-feedback");
    var panelRes = document.getElementById("lote-resultados-panel");
    var kpisBox = document.getElementById("lote-kpis");
    var metaBox = document.getElementById("lote-meta-info");
    var tbody = document.getElementById("lote-tbody");
    var btnDescarga = document.getElementById("btn-descargar-csv");
    var lastCsv = "";

    formLote.addEventListener("submit", async function (e) {
      e.preventDefault();
      if (!fileInput.files || !fileInput.files.length) {
        feedbackLote.innerHTML = '<div class="alert alert-danger">Seleccione un archivo CSV primero.</div>';
        return;
      }
      var fd = new FormData();
      fd.append("archivo", fileInput.files[0]);

      btnLote.disabled = true;
      loadingLote.classList.remove("hidden");
      feedbackLote.innerHTML = "";
      panelRes.classList.add("hidden");

      try {
        var res = await fetch("/api/predecir-lote", { method: "POST", body: fd });
        var data = await res.json();
        if (!res.ok || !data.ok) {
          var detallesHtml = "";
          if (Array.isArray(data.detalles) && data.detalles.length) {
            detallesHtml =
              '<ul class="clean-list">' +
              data.detalles
                .map(function (d) {
                  if (d.fila) {
                    return "<li>Fila " + escapeHtml(d.fila) + ": " + escapeHtml(d.error) + "</li>";
                  }
                  return "<li>Columna faltante: <code>" + escapeHtml(d.columna_faltante) + "</code></li>";
                })
                .join("") +
              "</ul>";
          }
          feedbackLote.innerHTML =
            '<div class="alert alert-danger"><strong>Error al procesar el lote:</strong> ' +
            escapeHtml(data.error || "Archivo inválido.") +
            detallesHtml +
            "</div>";
          return;
        }

        lastCsv = data.csv_resultado || "";
        metaBox.textContent =
          "Modelo: " + data.modelo + " (" + data.version + ") · Horizonte: " + data.horizonte_dias + " días.";

        kpisBox.innerHTML =
          '<div class="kpi-box"><span class="kpi-label">Registros evaluados</span><strong class="kpi-value">' +
          escapeHtml(data.total_filas) +
          "</strong></div>" +
          '<div class="kpi-box kpi-highlight"><span class="kpi-label">Clasificados con riesgo (1)</span><strong class="kpi-value">' +
          escapeHtml(data.total_en_riesgo) +
          "</strong></div>" +
          '<div class="kpi-box"><span class="kpi-label">Sin riesgo detectado (0)</span><strong class="kpi-value">' +
          escapeHtml(data.total_sin_riesgo) +
          "</strong></div>" +
          '<div class="kpi-box"><span class="kpi-label">% de registros en riesgo</span><strong class="kpi-value">' +
          escapeHtml(data.porcentaje_en_riesgo) +
          ' %</strong><span class="kpi-sub">Proporción del lote (no probabilidad individual)</span></div>';

        tbody.innerHTML = (data.resultados || [])
          .map(function (r) {
            var badgeCls = r.quiebre_stock_7d === 1 ? "diag-risk" : "diag-ok";
            return (
              "<tr>" +
              "<td>" + escapeHtml(r.fila) + "</td>" +
              "<td><code>" + escapeHtml(r.id_registro) + "</code></td>" +
              "<td>" + escapeHtml(r.fecha_corte) + "</td>" +
              "<td><code>" + escapeHtml(r.id_producto) + "</code></td>" +
              "<td>" + escapeHtml(r.bodega) + "</td>" +
              "<td><code>" + escapeHtml(r.id_proveedor) + "</code></td>" +
              "<td>" + escapeHtml(r.quiebre_stock_7d) + "</td>" +
              '<td><span class="diag-badge ' + badgeCls + '">' + escapeHtml(r.etiqueta) + "</span></td>" +
              "</tr>"
            );
          })
          .join("");

        panelRes.classList.remove("hidden");
      } catch (_err) {
        feedbackLote.innerHTML =
          '<div class="alert alert-danger">Error de red al enviar el archivo CSV.</div>';
      } finally {
        btnLote.disabled = false;
        loadingLote.classList.add("hidden");
      }
    });

    if (btnDescarga) {
      btnDescarga.addEventListener("click", function () {
        if (!lastCsv) return;
        var blob = new Blob(["\ufeff" + lastCsv], { type: "text/csv;charset=utf-8;" });
        var url = URL.createObjectURL(blob);
        var a = document.createElement("a");
        a.href = url;
        a.download = "resultados_quiebre_b192.csv";
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
        URL.revokeObjectURL(url);
      });
    }
  }
})();
