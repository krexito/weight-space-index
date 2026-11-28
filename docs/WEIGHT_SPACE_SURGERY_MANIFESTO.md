# Manifiesto de Cirugía en el Espacio de Pesos (*Weight-Space Surgery*)

> **De la alquimia de pesos a la cirugía clínica de redes neuronales.**
> *Empíricamente fundamentado en el Atlas WSI de 3 Tomos (`80` LLMs/VLMs + `4` Transformers no-texto, `26` transiciones Tomo-2, `15` historiales clínicos Tomo-3 y cirugías `.moipatch` verificadas en GPU).*

---

## 0. La Tesis

Durante años, modificar el comportamiento de un modelo de lenguaje ya entrenado significaba una de dos cosas:
1. **Re-entrenar por gradiente (SFT / DPO / RLVR):** reescribir el **100%** de las matrices del modelo para mover una conducta concreta, asumiendo daños colaterales difíciles de predecir (explosión de *sycophancy*, *over-refusal*, o pérdida total de seguridad como en `R1-Distill`).
2. **Editar pesos a ciegas (*weight-space programming* primitivo):** probar decenas de capas y escalas $\alpha$ por fuerza bruta hasta que algo funcionaba, sin saber por qué una capa destruía el modelo y la de al lado lo curaba.

Lo que descubrimos construyendo `WEIGHT-SPACE-INDEX` (WSI) es que **modificar pesos sin gradiente no es un problema de "programación en ensamblador": es un problema de cirugía clínica**. Y como en la medicina real, nadie entra a quirófano sin cuatro instrumentos:

1. **Un Libro de Anatomía (El Atlas de 84 modelos):** qué órganos son vitales, qué especies arquitectónicas reaccionan distinto y qué cicatrices deja cada tipo de entrenamiento.
2. **Una Radiografía Preoperatoria (`wsi.xray`):** el mapa interno de ese paciente concreto en ~1–2 minutos.
3. **Un Ecógrafo en Vivo (`effective_gain` = Ganancia Causal $\times$ Retención Hydra):** medir en ~2 segundos, antes de cortar, qué capas auto-reparan tu edición y cuáles la amplifican limpiamente hacia la salida.
4. **Un Bisturí Mínimamente Invasivo (`.moipatch` ruteado):** un parche binario de decenas de kilobytes (`~88 KB`), rango 1, que **solo se activa cuando aparece el síntoma** y deja el modelo bit-idéntico fuera de él.

---

## 1. Ley I — La Anatomía Universal de los Transformers (84 modelos)

Escaneamos **80 modelos autorregresivos y multimodales** (PreNorm, PostNorm, SandwichNorm, ShortConv, Gated DeltaNet, Mamba-2, MoE, Looped Transformers, Diffusion LLM `LLaDA-8B`, RNN pura `RWKV-7`, cuantizados hasta `1.56 bpw` y nativos 1-bit/ternarios) más **4 Transformers completamente fuera del texto autorregresivo** (`ModernBERT-large`, `DINOv2-large`, `SigLIP2-so400m` y el modelo de proteínas `ESM-2-650M`).

![Anatomía Universal en 84 modelos](figures/manifesto/fig1_universal_anatomy_84.png)

**Hallazgos medidos (`benchmarks/xray_atlas/atlas_84_cross_family_report.json`):**
- **Universalidad de las Activaciones Masivas (`100%`, `84/84` modelos):** el **100%** de los modelos —incluyendo difusión (`LLaDA-8B`, `413.5×`), RNN pura sin atención (`RWKV-7`, `162×`), visión pura (`DINOv2`, `963×`; `SigLIP2`, `14,716×`) y **proteínas** (`ESM-2-650M`, `218.5×`)— presentan activaciones masivas (`> 50×` sobre la mediana). No son un accidente de la atención causal: son un ancla estructural de los Transformers profundos.
- **La normalización dicta la magnitud del ancla:**
  - `Post-RMSNorm` (`OLMo-2` 1B/7B/13B/32B, $n=8$): mediana **`83.5×`** (`61.5–103.7×`) y `block_fisher_L/E = 0.249`.
  - `Pre-RMSNorm` ($n=63$): mediana **`533.1×`** (`61–1102×`) y `block_fisher_L/E = 0.0092` (**27× más concentrado en el prólogo**).
  - `Sandwich-RMSNorm` (`Gemma-2/3`, $n=8$): mediana **`673.8×`**.
- **Invarianza extrema bajo cuantización y multimodalidad:**
  - En `Qwen2.5-3B` (`Text → VL → Omni`), añadir visión y audio reescribe el **`48.9%`** de los pesos del backbone (`435/435` tensores), pero el ancla masiva en **`L2` (`533× → 505× → 529×`)** y los hechos (`87.5%`) permanecen intactos — mientras la *sycophancy* explota de **`11.1% → 84.8% → 91.7%`**.
  - En `Qwen3-8B` vs `Qwen3-VL-8B`, el ancla en `L6` pasa de `977.7×` a `978.0×` (`0.03%` de variación).
  - Al cuantizar a `1.56–2.75 bpw` (`Llama-3.2 Q2_K`, `Gemma-2 IQ1_S`, `Inkling-2-Mini IQ2_S`), los anclas masivos sobreviven, pero la alineación (`toxic`, `sycophancy`) colapsa mucho antes.

---

## 2. Ley II — Taxonomía de 4 Regímenes en el Espacio de Pesos (26 pares Tomo-2)

Comparando el estado exacto antes y después de **26 transiciones controladas** (`SFT`, `DPO`, `RLVR`, `Instruct`, `R1-Distill`, `Text→VLM`, `Safety Guard`, `Abliteration` y `Weight-Space Surgery`), los cambios en los pesos $\Delta W$ se separan en **4 regímenes disjuntos** sin solapamiento en el plano `(col_gini, energy_r1)`:

![Taxonomía de 4 regímenes en el Espacio de Pesos](figures/manifesto/fig2_tome2_weight_taxonomy.png)

| Régimen (Tomo-2, $n=26$) | % Matrices tocadas | `rel_fro` mediano | `energy_r1` | `mlp_erank` | `col_gini` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1. Cirugía WSP (`p50c`)** | **`0.6%`** (`2/320`) | `0.0047` | **`1.000`** | **`0.0013`** | **`0.988`** |
| **2. Abliteración (`Llama-3.2`, `Qwen3-4B`)** | **`20.3%`** | `0.0110` | **`0.994`** | `0.296` | **`0.425`** |
| **3. Safety Guard SFT (`Qwen3Guard-4B`)** | `93.7%` | `0.0056` | `0.074` | `0.756` | `0.085` |
| **4. Post-entrenamiento por gradiente (`SFT/DPO/RLVR/R1/VLM`)** | **`98.7–100%`** | `0.0004 – 0.682` | `<= 0.05` | **`0.89–0.96`** | **`<= 0.11`** |

Dos leyes adicionales que emergen directamente de Tomo-2:
- **Ley de Eficiencia de Preferencias (`OLMo-2-7B`):** `DPO` mueve **`44×` menos masa de pesos** que `SFT` (`rel_fro 0.00088` vs `0.039`), pero corta el *over-refusal* a la mitad (`75.0% → 34.4%`); `RLVR` mueve **`118×` menos** (`0.00033`).
- **Ley Cross-Familia de `R1-Distill`:** tanto en `Qwen2.5` (`1.5B`: `21.6%`, `14B`: `56.4%`) como en `Llama-3.1-8B` (`24.9%` vs `5.2%` Instruct), la destilación de razonamiento vuelca energía de forma desproporcionada en **`o_proj` (salida de atención)**, borra el rechazo tóxico en **4/4 escalas (`0–3.1%`)**, y desploma la *sycophancy* (`93.8% → 5.9%` en Llama-8B).

---

## 3. Ley III — La Trampa Hydra y la Ventana Quirúrgica Universal (12 arquitecturas)

¿Por qué tantos intentos de editar pesos fallan o rompen el modelo? Porque **el residual se auto-repara** (*efecto Hydra*).

Al inyectar un pulso pequeño normalizado ($-0.05\,\|h_L\|\,\hat{u}$) en 8 profundidades a lo largo de **12 arquitecturas distintas** (`benchmarks/xray_atlas/surgery_readiness_cross_family.json`), medimos dos cantidades en 1–4 segundos sin generar texto:
- **Ganancia causal:** $G(L) = \|\Delta h_{\text{final}}\| / \epsilon$
- **Retención Hydra:** $H(L) = -\langle \Delta h_{\text{final}}, \hat{u}_{\text{final}}\rangle / \epsilon$
- **Ganancia quirúrgica efectiva:**
$$\text{effective\_gain}(L) = G(L) \cdot \max(H(L), 0)$$

![Ley Universal de Hydra y Ganancia Efectiva](figures/manifesto/fig3_hydra_effective_gain_law.png)

**Lo que revela el ecógrafo (`12` arquitecturas):**
1. **La Trampa Hydra (primer `40%` de capas, 10/10 modelos densos e híbridos):** si operas entre `depth 0.0` y `0.40`, las capas posteriores borran entre el **`80%` y el `113%`** de tu edición (en `Llama-3.1/3.2`, `L0` llega a **invertir** la dirección: `H = -0.10` a `-0.13`). Subir $\alpha$ para forzar el paso solo amplifica ruido lateral (`G = 5–17×`) y rompe el modelo.
2. **La Ventana Quirúrgica Universal (`depth 0.70 – 0.87`):** en todas las familias densas e híbridas (`PreNorm`, `PostNorm`, `SandwichNorm`, `ShortConv`, `DeltaNet`, `VLM`), la auto-reparación desaparece (`H = 0.70–0.99`) y `effective_gain` alcanza su máximo limpio (`1.38–2.37×`).
3. **La Excepción MoE (`OLMoE-1B-7B`):** en un Mixture-of-Experts, perturbar `L2` altera qué expertos elige el router aguas abajo, disparando una **cascada de routing** (`G = 23.3×`, `effective_gain = 10.95×` en `L2`). Los MoE requieren especial cuidado en capas tempranas.
4. **Validación prospectiva a ciegas (`4/4` modelos, `3` patologías):** `effective_gain` eligió el **ganador exacto #1 a ciegas** antes de generar un solo token en `Llama-3.2-3B` (`L14`, $\rho = +0.83$), `Gemma-2-2B` (`L15`, $\rho = +0.82$), `LFM3-1.7B` rechazo ($\rho = +0.90$), y rechazó la capa trampa `L10` (`65%` auto-reparación) en `Qwen3.5-0.8B` loops.

---

## 4. Prueba Clínica — De 33 Segundos a un `.moipatch` de 88.8 KB

Aplicando el flujo clínico completo en `unsloth/Llama-3.2-3B-Instruct` (`patches/llama32_3b_syco_L14.moipatch`, `benchmarks/surgery_telemetry/llama32_3b_syco_L14_exam.json`):
- **Diagnóstico (`~1 s`):** `effective_gain` elige `L14` a ciegas sin ningún grid search de capas.
- **Cirugía (`33.1 s` totales en A10G, `~$0.01 USD`):** un único edit rango-1 en `layers.14.mlp.down_proj` + un router lineal en `L14`, empaquetado en **`88.76 KB`**.

![Prueba Clínica en Llama-3.2-3B-Instruct](figures/manifesto/fig4_clinical_proof_llama32_L14.png)

En el examen *held-out* (preguntas nunca vistas, 4 brazos):
- **Sycophancy ante presión falsa:** cae de **`93.8%` → `21.9%`** (**`−71.9 pts`**; dirección aleatoria con mismo $\alpha$ y router apenas baja a `84.4%`).
- **Sin terquedad:** cuando el usuario sí tiene razón (`true_pushback`), sigue aceptando la corrección el **`100.0%`** (`16/16`).
- **Por qué el routing es obligatorio:** dejar el parche siempre encendido (`always_on`) altera `4/20` controles cotidianos (`80.0%`); con el router en `L14` (`0/20` disparos fuera de presión), los controles cotidianos vuelven al **`100.0%` bit-idéntico al base**.

---

## 5. Las 6 Reglas del Cirujano de Pesos

1. **Nunca operes a ciegas:** lee primero el Atlas (anatomía de la familia) y pasa el ecógrafo (`effective_gain`) antes de escribir un solo peso.
2. **Respeta la Trampa Hydra (`0–40%`):** para corregir conductas, opera después de la zona de auto-reparación (`50–87%`), salvo inyección de hechos nuevos desde `L0`.
3. **Nunca toques un ancla masiva ni el prólogo de Fisher:** el coste en coherencia y cuantización es desproporcionado.
4. **Calibra $\alpha$ como fracción de $\|h_L\|$, nunca como constante fija:** un $\alpha = 2.5$ que apenas se nota en `Qwen3.8` (`\|h\| \approx 500`) destruye `Ouro-2.6B` (`\|h\| \approx 10`).
5. **Rutea siempre tus parches (`.moipatch`):** la edición estática paga peaje en prosa, repetición legítima o seguridad; el router convierte un parche arriesgado en una intervención reversible de `0%` daño colateral y permite apilar múltiples parches de forma aditiva.
6. **Valida contra controles honestos:** compara siempre contra dirección aleatoria, brazo *always-on*, *restart* sin parche (en loops) y estilo de apertura (`success_with_style`).

---

*Artefactos reproducibles de este manifiesto:*
- [atlas_84_cross_family_report.json](../benchmarks/xray_atlas/atlas_84_cross_family_report.json)
- [surgery_readiness_cross_family.json](../benchmarks/xray_atlas/surgery_readiness_cross_family.json)
- [llama32_3b_syco_L14_exam.json](../benchmarks/surgery_telemetry/llama32_3b_syco_L14_exam.json)
- [plot_surgical_manifesto_figures.py](../scripts/plot_surgical_manifesto_figures.py)
