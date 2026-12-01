# Path Tracer em tempo real para Godot 4.7.2

Path tracer Monte Carlo **real**, executado na GPU por *compute shaders* do
`RenderingDevice` do Godot 4.7.2. A imagem é calculada pelo transporte de luz
(equação de renderização de Kajiya) ao longo de caminhos de raios: não há
reflexos *screen-space*, GI pré-calculada, nem iluminação falsa.

![Cornell Box, 1024 spp, sem denoiser](docs/images/cornell_1024spp_raw.png)

| Cornell Box 64 spp + denoiser | Cena complexa 512 spp + denoiser |
|---|---|
| ![](docs/images/cornell_64spp_denoised.png) | ![](docs/images/complex_512spp_denoised.png) |

> **Como estas imagens foram geradas:** Godot 4.7.2 oficial (Linux x86_64),
> Vulkan 1.4 via **Mesa llvmpipe/lavapipe (GPU por software, na CPU)** dentro
> de Xvfb. O projeto **não foi executado em uma GPU física** neste ambiente —
> ver [Limitações](#limitações-conhecidas).

---

## Sumário

1. [O que está implementado](#o-que-está-implementado)
2. [Instalação e execução](#instalação-e-execução)
3. [Usando em suas cenas](#usando-em-suas-cenas)
4. [Arquitetura](#arquitetura)
5. [Algoritmos e fundamentos](#algoritmos-e-fundamentos)
6. [Convenções físicas e mapeamento do Godot](#convenções-físicas-e-mapeamento-do-godot)
7. [Interface](#interface)
8. [Testes realizados](#testes-realizados)
9. [Limitações conhecidas](#limitações-conhecidas)
10. [Fontes consultadas](#fontes-consultadas)

---

## O que está implementado

| Área | Implementação |
|---|---|
| Geração de raios | Matriz de projeção da própria `Camera3D` (`get_camera_projection().inverse()`), logo FOV, `keep_aspect`, *frustum offset* e câmera ortogonal seguem o rasterizador; *jitter* sub-pixel aleatório (anti-aliasing); lente fina (profundidade de campo) opcional |
| Interseção | Möller–Trumbore (raio-triângulo), *slab test* robusto (raio-AABB), *offset* de origem de Wächter & Binder contra auto-interseção, triângulos degenerados descartados na construção |
| Aceleração | BVH de dois níveis: **BLAS** por `Mesh` (SAH binned, construída na CPU uma única vez e mantida em cache) + **TLAS** sobre instâncias (reconstruída só quando transformações mudam). Suporta `MeshInstance3D` e `MultiMeshInstance3D` |
| Transporte de luz | Path tracing unidirecional com múltiplos *bounces*, *throughput* de energia, roleta russa (com escala por η² como no PBRT-v4) |
| Monte Carlo | PCG (Jarzynski & Olano), amostragem cosseno, amostragem GGX de normais visíveis (Heitz 2018), Fresnel dielétrico na escolha reflexão/refração, **NEE** (amostragem explícita de luzes) e **MIS** (heurística de potência, Veach) |
| Materiais | Lambert; GGX + Smith (G2 correlacionado) Cook-Torrance; metal com Fresnel de Schlick (F0 = cor base); dielétrico liso/rugoso (reflexão + refração por Snell, Fresnel exato, reflexão interna total); clearcoat; emissivo (uma ou duas faces); **translucidez fina** (`backlight` do Godot: transmissão difusa em folhas/grama); **recorte por alfa** (`ALPHA_SCISSOR`/`ALPHA_HASH`, testado dentro da travessia do BVH para raios de câmera e de sombra) |
| Meios | Absorção de Beer-Lambert e espalhamento homogêneo com fase Henyey-Greenstein dentro de objetos transmissivos (amostragem cromática de distância, PBRT-v3) |
| Luzes | `DirectionalLight3D` (disco solar de `light_angular_distance`), `OmniLight3D`/`SpotLight3D` (pontuais, ou esféricas com `light_size`), `AreaLight3D` (retângulo), malhas emissivas, ambiente (cor, céu do `Environment`, HDRI) com amostragem por importância |
| Acumulação | Progressiva (soma exata, converge para o valor esperado) e temporal (reprojeção estilo SVGF quando a câmera se move) |
| Redução de ruído | Estimativa de variância por pixel, filtro À-Trous guiado por variância/normal/profundidade sobre radiância demodulada (Dammertz 2010 / SVGF), clamp de *fireflies* opcional |
| Exibição | Exposição (EV), *tonemapping* Linear / Reinhard / ACES (ajuste de S. Hill), sRGB, vistas de depuração (albedo, normal, profundidade, erro relativo, spp) |
| Integração | Coleta automática da cena, detecção de mudanças por categoria, reinício automático da acumulação |

---

## Instalação e execução

Requisitos:

- **Godot 4.7.2** (versão usada no desenvolvimento e nos testes: `4.7.2.stable.official.ed1daf0bf`).
- Renderizador **Forward+** ou **Mobile** (o `RenderingDevice` não existe no
  Compatibility/OpenGL). O projeto já vem configurado como Forward+.
- GPU com suporte a Vulkan (driver usado nos testes: Vulkan 1.4/lavapipe).

Passos:

1. Clone o repositório e abra `project.godot` no Godot 4.7.2. Na primeira
   abertura o editor importa os shaders `.glsl` (compilados para SPIR-V pelo
   importador `RDShaderFile`).
2. Execute (F5). Abre um **menu inicial** (`res://path_tracing/menu/main_menu.tscn`)
   para escolher a Floresta, a Cornell Box ou a Cena complexa. Dentro de
   qualquer cena, **Esc** volta ao menu.
3. Câmera: botão direito do mouse + mover para olhar, **WASD** para andar,
   **Q/E** desce/sobe, **Shift** acelera.

Linha de comando (o mesmo que foi usado para validar):

```bash
# Importa (gera .godot/ e compila os shaders)
godot --headless --path . --import
# Roda a suíte de testes quantitativos (precisa de um dispositivo Vulkan)
godot --path . res://path_tracing/tests/test_runner.tscn
# Renderiza uma imagem offline
godot --path . res://path_tracing/tests/capture.tscn -- \
    --scene=res://path_tracing/demo/cornell_box.tscn --spp=256 --width=640 \
    --denoise=1 --out=/caminho/absoluto/imagem.png
```

> **Ao editar arquivos `.glslinc`**: o importador do Godot só observa o `.glsl`
> principal (comparação por MD5) e não segue `#include`. Depois de alterar um
> include, reimporte o shader principal (FileSystem → botão direito →
> *Reimport*) ou apague `.godot/imported/*.glsl-*`.

---

## Usando em suas cenas

1. Adicione um nó `PathTracer` (script `res://path_tracing/core/path_tracer.gd`,
   `class_name PathTracer`) à cena 3D.
2. `scene_root_path`: nó cujos descendentes serão traçados (padrão: o pai).
   `camera_path`: câmera (padrão: a câmera atual do viewport).
3. Opcional: instancie `res://path_tracing/ui/path_tracer_ui.tscn` e aponte
   `path_tracer_path` para o `PathTracer`.

O resultado é mostrado em um `TextureRect` de tela cheia através de um
`Texture2DRD` que embrulha a imagem da GPU (sem cópia para a CPU).

Materiais:

- `StandardMaterial3D`/`ORMMaterial3D` são convertidos automaticamente
  (albedo + textura, metallic + textura/canal, roughness + textura/canal,
  `metallic_specular` → IOR, emissão + textura + operador, clearcoat,
  `uv1_scale/offset`; `cull_mode = CULL_DISABLED` ⇒ emissão nas duas faces).
- **`PathTracingMaterial`** (`extends StandardMaterial3D`): adiciona o que o
  `BaseMaterial3D` não possui — `pt_transmission`, `pt_ior`, absorção
  (`pt_absorption_color` a `pt_absorption_distance` metros), espalhamento
  (`pt_scattering_color`, `pt_scattering_density`, `pt_scattering_anisotropy`)
  e `pt_two_sided_emission`. Como continua sendo um `StandardMaterial3D`, o
  rasterizador do Godot ainda o desenha (pré-visualização).
- `ShaderMaterial` não pode ser avaliado (código arbitrário); coloque um
  `BaseMaterial3D` no metadado `path_tracing_material` do material ou do
  `MeshInstance3D` para definir o equivalente físico.

Metadados reconhecidos:

| Metadado | Onde | Efeito |
|---|---|---|
| `path_tracing_exclude = true` | qualquer nó | o nó e seus filhos são ignorados (ex.: luz só de pré-visualização raster) |
| `path_tracing_material` | `MeshInstance3D` ou `Material` | material usado pelo path tracer |

---

## Cena de floresta

`res://path_tracing/demo/forest/forest.tscn` — floresta gerada proceduralmente
(semente fixa) e renderizada pelo path tracer:

![Floresta, 128 spp + denoiser](docs/images/forest_128spp_denoised.png)

| Elemento | Como foi feito |
|---|---|
| Árvores e arbustos | `forest/tree_generator.gd`: **port para GDScript do algoritmo do [EZ-Tree](https://github.com/dgreenheck/ez-tree)** (Daniel Greenheck, licença MIT): crescimento por seções com "gnarliness", torção e força de crescimento, galhos filhos com amostragem estratificada, cartões de folha cruzados. Presets copiados dos JSON do EZ-Tree (carvalho, freixo, álamo, pinheiro, arbusto) |
| Texturas | Casca: fotos **ambientCG Bark001/007/012 (CC0)**; folhas: PNGs com alfa do EZ-Tree (MIT), baixados do GitHub (Git LFS). Atribuição em `forest/textures/LICENSE.md` |
| Grama | Lâminas individuais curvadas e afiladas (7 triângulos cada), translúcidas, em patches de 2×2 m instanciados por `MultiMesh` |
| Terreno | Malha de 120×120 células com altura de `FastNoiseLite`; textura de chão gerada (solo, musgo, folhas secas) |
| Pedras, tronco caído | Esferas deformadas por ruído 3D; cilindro com casca |
| Luz | `DirectionalLight3D` (sol, 0,53° de diâmetro) + céu `ProceduralSkyMaterial` |
| Escala | ~189 mil triângulos únicos em 763 instâncias (MultiMesh → TLAS); geração em ~0,6 s |

O `ForestBuilder` é `@tool`: a floresta também aparece na viewport do editor
(rasterizada). Parâmetros no Inspetor: `forest_seed`, `area`, `tree_count`,
`bush_count`, `grass_extent`.

**Sol duplicado**: um céu do Godot que "vê" a `DirectionalLight3D` desenha o
disco solar no mapa de radiância, e o path tracer somaria o sol duas vezes
(mapa de ambiente + luz). Nas cenas, a luz usa `sky_mode = Light Only`; faça
o mesmo nas suas cenas com céu procedural/físico.

Comparação com o rasterizador do Godot na mesma vista:
![Floresta no rasterizador](docs/images/forest_godot_raster.png)

Fontes consultadas para a floresta: código e presets do EZ-Tree
(`src/lib/tree.js`, `src/lib/presets/*.json`) e o arquivo de atribuição de
texturas do projeto. Sites de assets (Poly Haven, ambientCG, Sketchfab, Kenney)
não eram acessíveis daqui; só o GitHub.

---

## Arquitetura

```
path_tracing/
├── core/
│   ├── path_tracer.gd        Nó PathTracer: configurações, câmera, detecção de mudanças,
│   │                         modo de acumulação, UBO por quadro, exibição (Texture2DRD)
│   ├── scene_collector.gd    Extrai malhas/instâncias/materiais/luzes; BLAS em cache;
│   │                         TLAS; triângulos emissivos; distribuição de seleção de luzes
│   ├── gpu_renderer.gd       Todos os recursos do RenderingDevice; grava o trabalho por quadro
│   └── environment_map.gd    Mapa de ambiente equiretangular + CDFs (amostragem por importância)
├── acceleration/
│   └── bvh_builder.gd        BVH binned SAH (BLAS e TLAS) e codificação dos nós
├── materials/
│   ├── path_tracing_material.gd   StandardMaterial3D + parâmetros físicos extras
│   ├── material_converter.gd      Material do Godot -> struct da GPU (144 bytes)
│   └── texture_registry.gd        Texturas -> Texture2DArray RGBA8
├── shaders/
│   ├── path_trace.glsl       Geração de raios + integrador (1 amostra/pixel por dispatch)
│   ├── accumulate.glsl       Acumulação progressiva / reprojeção temporal / buffers-guia
│   ├── denoise.glsl          Preparação (demodulação + variância) e iterações À-Trous
│   ├── display.glsl          Exposição, tonemapping, sRGB, depuração, estatísticas
│   └── include/              common, scene_data, sampling, intersection, bsdf, lights, integrator
├── ui/                       Painel de controle (path_tracer_ui.tscn)
├── demo/                     cornell_box.tscn, complex_scene.tscn, câmera, scripts de demo
└── tests/                    test_runner.tscn (validação analítica), capture.tscn (render offline)
```

### Fluxo por quadro

```
Thread principal (_process)                         Thread de renderização (call_on_render_thread)
──────────────────────────                          ───────────────────────────────────────────────
1. ambiente mudou?  -> recalcula mapa + CDFs  ─┐
2. SceneCollector.update():                    ├──► upload_buffer() (só o que mudou)
   malhas novas -> BLAS (cache)                │
   transformações -> instâncias + TLAS         │
   materiais/luzes -> bytes (comparados)       ┘
3. câmera/config mudou? -> modo RESET / TEMPORAL / PROGRESSIVE
4. empacota UBO (400 bytes)  ───────────────────────► render():
                                                      compute list:
                                                        path_trace × spp_por_quadro (+ barreiras)
                                                        accumulate (reset/progressivo/temporal)
                                                        denoise: prepare + N iterações À-Trous
                                                        display -> imagem RGBA8 (Texture2DRD)
```

### Justificativas técnicas

- **`RenderingDevice` principal + `Texture2DRD` + `call_on_render_thread`**:
  é o padrão da demo oficial `compute/texture` do Godot. A imagem final é
  exibida sem readback; o dispositivo principal submete os comandos com o
  quadro e insere barreiras automaticamente (no 4.7.2 `RenderingDevice.barrier()`
  é obsoleto e "não faz nada"); entre *dispatches* dependentes da mesma
  *compute list* usa-se `compute_list_add_barrier()`.
- **BVH em software no compute shader** em vez do ray tracing por hardware:
  o Godot 4.7 expõe uma API **experimental** (`blas_create`, `tlas_create`,
  `raytracing_pipeline_create`, `SUPPORTS_RAY_QUERY`) que usa os núcleos de
  ray tracing da GPU (RT cores). Ela **não foi usada** nesta versão: a BVH em
  compute roda em qualquer GPU com compute shaders, inclusive sem hardware de
  ray tracing. *Correção*: uma versão anterior deste README dizia que o
  lavapipe não oferecia ray tracing; isso não foi verificado na época e está
  errado — o Mesa 25.2 lavapipe usado aqui expõe `VK_KHR_ray_tracing_pipeline`
  e `VK_KHR_ray_query`, e o Godot 4.7.2 reporta
  `SUPPORTS_RAYTRACING_PIPELINE = true` (e `SUPPORTS_RAY_QUERY = false`).
- **Dois níveis (BLAS/TLAS)**: mover objetos só reconstrói a TLAS (dezenas de
  nós), nunca as BLAS. Índices das BLAS são locais à malha; cada instância
  carrega as bases (nó, triângulo, vértice), então concatenar malhas nos
  buffers não exige reindexação na CPU.
- **BVH construída em GDScript**: sem dependências nativas (GDExtension
  exigiria compilar para cada plataforma). Custo medido na CPU deste
  ambiente: `SphereMesh` padrão (4 096 triângulos) em 70 ms, `TorusMesh`
  96×48 (9 216 triângulos) em 184 ms — pago uma única vez por malha.
- **Um dispatch por amostra**: evita *dispatches* longos (TDR) e permite
  ajustar amostras por quadro.
- **Includes `.glslinc` de um nível**: o importador `RDShaderFile` do 4.7.2
  (`editor/import/resource_importer_shader_file.cpp`) cola o texto incluído
  sem processar includes aninhados; a extensão `.glslinc` impede que o editor
  tente importar os fragmentos como shaders.

---

## Algoritmos e fundamentos

**Equação de renderização** (Kajiya 1986):
`L(x,ωo) = Le(x,ωo) + ∫ f(x,ωi,ωo) L(x',−ωi) |cos θi| dωi`, estimada por
caminhos aleatórios. Em cada vértice não-especular:

1. **NEE**: uma luz é escolhida por uma distribuição discreta proporcional à
   potência estimada (luzes analíticas, triângulos emissivos e ambiente);
   amostra-se um ponto/direção e testa-se a visibilidade com um raio de sombra.
2. **Amostragem da BSDF**: escolhe-se um lóbulo (difuso, especular, dielétrico,
   clearcoat) por probabilidades que dependem só de ωo; o peso usa a pdf de
   **mistura** de todos os lóbulos não-delta (estimador sem viés).
3. **MIS** (heurística de potência, β = 2) entre 1 e 2 para todo emissor que
   possa ser atingido por ambos (triângulos emissivos, esferas/retângulos de
   luz, ambiente, disco solar). Para triângulos emissivos a probabilidade de
   seleção é `potência/potência_total`, recomputável localmente no acerto.
4. **Roleta russa** a partir do bounce configurado, com `η²` acumulado.

**Materiais** (`shaders/include/bsdf.glslinc`): GGX/Trowbridge-Reitz,
`α = roughness²`; Smith G2 com correlação de altura (Heitz 2014); amostragem
VNDF (Heitz 2018); dielétrico portado do `DielectricBxDF` do PBRT-v4 (lisos
são deltas quando `α < 10⁻³`); difuso ponderado por `(1−Fd(ωo))(1−Fd(ωi))`
para conservar energia; transmissão escalonada por `1/η²` (transporte de
radiância).

**Ambiente**: distribuição 2D constante por partes `f = lum · sin θ`
(CDF marginal + condicional), pdf em ângulo sólido `p(u,v)/(2π² sin θ)`.

**Denoiser**: variância da média por pixel `Var = (E[l²] − E[l]²)/N`, a
partir de momentos acumulados; filtro À-Trous 5×5 (B3-spline) com pesos de
normal, profundidade (gradiente de tela) e luminância normalizada pelo desvio
padrão pré-filtrado (SVGF). Como a variância cai com `1/N`, o filtro se
desliga sozinho à medida que a imagem converge — o denoiser não substitui o
transporte de luz.

---

## Convenções físicas e mapeamento do Godot

Verificado no código-fonte do Godot 4.7.2 (`servers/rendering/renderer_rd/storage_rd/light_storage.cpp`,
`.../shaders/scene_forward_lights_inc.glsl`, `.../shaders/environment/sky.glsl`, `.../shaders/effects/copy.glsl`):

| Godot | Path tracer |
|---|---|
| `light_color` | convertido de sRGB para linear (como o Godot) |
| `light_energy` (unidades não-físicas) | multiplicado por π, como `light_storage.cpp`: intensidade `I = π·energy·cor` (omni/spot) ou irradiância `E = π·energy·cor` (direcional). Assim um plano branco sob uma direcional de energia 1 tem radiância 1, como no raster |
| Atenuação omni/spot | padrão: **inverso do quadrado físico** (ignora `omni_range`/`omni_attenuation`). Opção `godot_light_falloff`: usa a curva do Godot `janela(d, range)·d^(−attenuation)` |
| `spot_angle`, `spot_angle_attenuation` | perfil idêntico ao do Godot: `1 − rim^(1/spot_angle_attenuation)` (o Godot envia o inverso ao shader) |
| `light_size` (omni/spot) | **interpretado como raio** da esfera emissora (o shader do Godot usa `size/distância`). Radiância `L = I/(π r²)`, que reproduz `I/d²` |
| `light_angular_distance` | diâmetro angular do disco solar (doc: "Sol ≈ 0,5"); meio-ângulo = valor/2 |
| `AreaLight3D` | retângulo `area_size` emitindo para −Z, uma face. **Convenção própria**: `L = π·energy·cor/área` (se `area_normalize_energy`) ou `π·energy·cor`. O Godot usa LTC e o brilho pode não coincidir exatamente com o raster |
| `emission × emission_energy_multiplier` | radiância emitida (mesma escala do raster) |
| Céu `PanoramaSkyMaterial` | lido diretamente da imagem (HDR), `× energy_multiplier × background_energy_multiplier`; mapeamento `u = atan2(x, −z)/2π`, `v = acos(y)/π` (igual a `sky.glsl`); `sky_rotation` aplicada como no Godot |
| Outros céus (procedural, físico, shader) | `RenderingServer.sky_bake_panorama(sky, 1.0, …)`. **Medido**: com céu constante `c` e `background_energy_multiplier = E`, raster = `c·E`, `sky_bake_panorama` = `c·E`, `environment_bake_panorama` = `c·E²` (aplica E duas vezes) — por isso usa-se o primeiro. O bake só existe depois que o Godot renderizou o céu uma vez; até lá o path tracer tenta de novo nos quadros seguintes |
| `BG_COLOR` / `BG_CLEAR_COLOR` | radiância constante |

---

## Interface

Painel (`H` esconde/mostra): spp alvo, amostras por quadro, bounces máximos,
roleta russa, NEE, MIS, clamp de fireflies, acumulação temporal, escala de
resolução, largura de renderização, denoiser (liga/força/iterações/sigma),
exposição, tonemapper, vista de depuração, FOV da câmera, profundidade de
campo, intensidade do ambiente, falloff do Godot, texturas, reiniciar
acumulação, salvar captura. Mostra amostras acumuladas, barra de progresso,
**erro relativo médio** (desvio padrão da média / média, calculado na GPU) e a
fração de pixels abaixo de 2 % de erro. Atalhos: `Tab` alterna para o
rasterizador do Godot (comparação), `R` reinicia, `P` salva PNG.

![Interface](docs/images/ui.png)

---

## Testes realizados

Todos executados neste ambiente: Godot 4.7.2 oficial + Vulkan/lavapipe em
Xvfb (`godot --path . res://path_tracing/tests/test_runner.tscn`). As cenas
são construídas em código para que o valor esperado seja conhecido.

**Resultado da última execução: 35 verificações, 0 falhas.**

| Teste | Esperado | Obtido | Erro |
|---|---|---|---|
| BVH: travessia (layout exato da GPU) vs força bruta, 2 000 triângulos, 500 raios | 0 divergências | 0 divergências (13,7 nós visitados em média de 3 835) | — |
| *White furnace*: esfera difusa albedo 0,8 em ambiente uniforme = 1 | 0,8 | 0,79941 | 0,07 % |
| *White furnace*: vidro liso IOR 1,5 (conservação de energia) | 1 | 1,00000 | 0,00 % |
| *White furnace*: espelho perfeito F0 = 1 | 1 | 1,00000 | 0,00 % |
| *White furnace*: vidro rugoso (rugosidade 0,5) | ≤ 1 | 0,8867 | perda esperada (microfacetas de espalhamento simples) |
| Luz pontual sobre plano difuso: `L = a·E/h²` | 0,44444 | 0,44444 | 0,00 % |
| Luz esférica **só com amostragem de BSDF** (NEE desligado) | 0,44444 | 0,44639 | 0,44 % |
| Luz esférica r = 0,3 (NEE + MIS) | 0,44444 | 0,44445 | 0,00 % |
| Luz direcional: `L = a·E·cos θ` | 0,77942 | 0,77942 | 0,00 % |
| Quad emissivo (NEE + MIS) vs fator de forma analítico | 0,35918 | 0,35989 | 0,20 % |
| `AreaLight3D` vs fator de forma analítico | 0,37614 | 0,37920 | 0,81 % |
| Spot no eixo / fora do cone | 0,99990 / 0 | 0,99968 / 0 | 0,02 % |
| Sombra dura de um oclusor (umbra) | 0 | 0 | — |
| Céu `PanoramaSkyMaterial` vs rasterizador (6 direções, com `sky_rotation` e energia) | raster | iguais (≤ 0,003) | — |
| Céu por shader customizado via bake vs rasterizador (6 direções) | raster | iguais (≤ 0,002) | — |
| Arquivo HDRI (EXR) vs rasterizador (2 direções) | raster | iguais (≤ 0,003) | — |
| Convergência Monte Carlo: RMSE(16 spp)/RMSE(64 spp) | ≈ 1,96 | 2,048 | dentro da faixa 1,6–2,4 |
| *White furnace*: folha fina translúcida (albedo 0,8, backlight 0,4) | 0,8 | 0,80057 | 0,07 % |
| Translucidez com luz por trás: `L = a·backlight·E` | 0,45 | 0,45000 | 0,00 % |
| Oclusor com recorte alfa total não projeta sombra | 0,25 | 0,25000 | 0,00 % |
| Esfera com recorte alfa total é invisível | 1 | 1,00000 | 0,00 % |


Outros testes manuais/visuais executados:

- Compilação dos 4 shaders pelo importador oficial do Godot e por `glslangValidator` (Vulkan 1.1).
- Cornell Box e cena complexa renderizadas (imagens acima), incluindo
  texturas, `MultiMesh`, as quatro classes de luz, céu procedural via bake,
  vidro liso/fosco/absorvente, meio espalhante, clearcoat, metais.
- Acumulação temporal com câmera em órbita (`capture.tscn --orbit=0.5 --temporal=1`).
- Cena vazia (sem geometria): detectou-se e corrigiu-se um laço infinito na
  GPU causado por uma TLAS vazia (caixas "invertidas" ±∞ passam no *slab test*).

Desempenho: **não medido em GPU real**. No llvmpipe (CPU, 4 núcleos):
Cornell Box (8 266 triângulos, 8 bounces) a 640×360 levou 152 s para 1024 spp;
cena complexa (28 110 triângulos, 33 instâncias, 4 luzes, 10 bounces) a
640×360 levou 125 s para 512 spp. Números de GPU por software não representam
uma GPU física.

Comparação com o rasterizador do Godot (mesma cena, tecla `Tab`):
![Raster do Godot](docs/images/cornell_godot_raster.png)

---

## Limitações conhecidas

Não implementado / não verificado (nada disto é anunciado como funcional):

1. **Execução em GPU física não verificada**: apenas Vulkan via lavapipe.
   Direct3D 12 e Metal (também suportados pelo `RenderingDevice`) não foram testados.
2. **Ray tracing por hardware** (API experimental do 4.7) **não usado**: os RT
   cores de placas RTX/RDNA2+/Arc ficam ociosos. A API está disponível e é
   testável neste ambiente (ver Justificativas técnicas), mas não foi implementada.
3. **Denoisers externos**: Intel Open Image Denoise (biblioteca C++, CPU/GPU)
   e NVIDIA OptiX (somente NVIDIA/CUDA) exigiriam uma GDExtension nativa e
   interoperação de memória (ou readback) entre o `RenderingDevice` e o
   dispositivo do denoiser. **Não integrados.** O denoiser incluído é um
   À-Trous guiado por variância com reprojeção temporal (inspirado em SVGF,
   simplificado: sem filtragem temporal separada dos momentos).
4. **Geometria**: malhas esqueletais/blend shapes usam os dados de repouso;
   `CSGShape3D`, `GridMap`, partículas, `Sprite3D`/`Label3D` não são coletados.
   Superfícies não-triangulares são ignoradas. A BVH é construída em GDScript
   (cenas com milhões de triângulos teriam construção lenta). Sem *refit* para
   malhas deformáveis.
5. **Materiais**: `ShaderMaterial` não é avaliado; mapas normais, AO, altura,
   detalhe, *rim*, anisotropia, *subsurface scattering*, `backlight_texture`,
   cores de vértice e transparência por mistura (`TRANSPARENCY_ALPHA`, exceto
   via `PathTracingMaterial`) não são suportados. O `backlight` é interpretado
   como fração transmitida que conserva energia (o Godot soma a luz traseira sem
   reduzir a reflexão). Texturas são reamostradas para um tamanho fixo (padrão
   512²) sem mipmaps.
6. **Luzes**: unidades físicas de luz do Godot não suportadas (aviso emitido);
   `light_projector`, `area_texture`, máscaras de cull, `shadow_enabled = false`
   e luzes negativas não são respeitados (luzes sempre projetam sombras; luzes
   negativas são ignoradas).
7. **Transporte**: path tracing unidirecional — cáusticas (caminhos
   difuso→especular→luz) convergem devagar e geram *fireflies*; NEE não
   atravessa interfaces dielétricas; meios só existem dentro de objetos
   transmissivos fechados; dielétricos aninhados não têm prioridade; sem
   dispersão espectral (RGB).
8. **Microfacetas de espalhamento simples** perdem energia em rugosidades altas
   (vidro com rugosidade 0,5: 0,887 no furnace test).
9. **Reprojeção temporal** só compensa o movimento da câmera; reflexos e
   objetos em movimento podem deixar rastro (objetos que se movem reiniciam a
   acumulação).
10. Testado apenas no modelo de thread de renderização padrão; o `PathTracer`
    roda em tempo de execução (não como pré-visualização no editor).
11. Memória: 13 imagens na resolução interna (8 RGBA32F, 2 RGBA16F, 2 R32F, 1 RGBA8): 156 bytes/pixel, ~320 MB em 1920×1080.

---

## Fontes consultadas

Os sites `docs.godotengine.org` e `forum.godotengine.org` **não eram
acessíveis** a partir deste ambiente (rede restrita). Foram usadas, em seu
lugar, fontes primárias equivalentes obtidas via GitHub:

- Código-fonte do Godot na tag `4.7.2-stable` (`ed1daf0bf`):
  `doc/classes/RenderingDevice.xml`, `RenderingServer.xml`, `Light3D.xml`,
  `AreaLight3D.xml`, `SpotLight3D.xml`, `OmniLight3D.xml`, `Viewport.xml`, …;
  `editor/import/resource_importer_shader_file.cpp`;
  `servers/rendering/rendering_device_binds.cpp`, `rendering_device.cpp`;
  `servers/rendering/renderer_rd/storage_rd/light_storage.cpp/.h`;
  `servers/rendering/renderer_rd/shaders/scene_forward_lights_inc.glsl`,
  `light_data_inc.glsl`, `environment/sky.glsl`, `effects/copy.glsl`;
  `servers/rendering/renderer_rd/environment/sky.cpp`;
  `scene/resources/environment.cpp`, `scene/resources/3d/sky_material.cpp`, `scene/3d/light_3d.cpp`.
- `extension_api.json` gerado pelo próprio binário 4.7.2 (`--dump-extension-api`)
  para conferir assinaturas de todos os métodos usados.
- Repositório `godotengine/godot-docs` (`tutorials/shaders/compute_shaders.rst`).
- Repositório `godotengine/godot-demo-projects` (`compute/texture`).
- Literatura:
  J. Kajiya, *The Rendering Equation*, SIGGRAPH 1986;
  M. Pharr, W. Jakob, G. Humphreys, *Physically Based Rendering* 3ª e 4ª ed. (pbrt.org);
  E. Veach, tese de doutorado (MIS), 1997;
  E. Heitz, *Understanding the Masking-Shadowing Function…*, JCGT 2014;
  E. Heitz, *Sampling the GGX Distribution of Visible Normals*, JCGT 2018;
  B. Walter et al., *Microfacet Models for Refraction through Rough Surfaces*, EGSR 2007;
  T. Möller, B. Trumbore, *Fast, Minimum Storage Ray/Triangle Intersection*, 1997;
  I. Wald, *On fast Construction of SAH-based BVHs*, IRT 2007;
  J. Bikker, *How to build a BVH* (série de artigos), 2022;
  C. Wächter, N. Binder, *A Fast and Robust Method for Avoiding Self-Intersection*, Ray Tracing Gems, 2019;
  T. Ize, *Robust BVH Ray Traversal*, JCGT 2013;
  M. Jarzynski, M. Olano, *Hash Functions for GPU Rendering*, JCGT 2020;
  T. Duff et al., *Building an Orthonormal Basis, Revisited*, JCGT 2017;
  P. Shirley, K. Chiu, *A Low Distortion Map Between Disk and Square*, 1997;
  H. Dammertz et al., *Edge-Avoiding À-Trous Wavelet Transform…*, HPG 2010;
  C. Schied et al., *Spatiotemporal Variance-Guided Filtering*, HPG 2017;
  S. Hill, ajuste do ACES (BakingLab, licença MIT);
  J. R. Howell, *A Catalog of Radiation Heat Transfer Configuration Factors* (fator de forma do retângulo usado nos testes).
