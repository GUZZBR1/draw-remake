# ADR 0004 — CI única e releases hash-endereçados de modelos

Data: 2026-12-05. Status: aceito.

## Contexto

Os vídeos brutos de treinamento ficam fora do git por tamanho e privacidade; o treino continua podendo
rodar em Kaggle/Colab ou em uma máquina local. O artefato que o produto consome, porém, é pequeno:
um ONNX abaixo do orçamento arquitetural e um manifesto JSON com hash, parâmetros e métricas.
Publicar esse artefato manualmente criaria divergência entre commit, modelo testado e release pública.

## Decisão

Manter uma única workflow de CI em `.github/workflows/ci.yml`:

1. todo push para `main` e todo pull request compila o núcleo C++ em `ubuntu-24.04`, executa CTest,
   valida os manifests e faz smoke test de inferência ONNX em CPU;
2. somente depois desses testes, e somente em `main`/`workflow_dispatch`, um job varre
   `models/**/*.onnx` e publica os artefatos que ainda não têm release;
3. cada `.onnx` precisa ter um `.json` vizinho com `model_sha256` correto, `parameters` positivo e
   `metrics` não vazio. O validador também impõe os limites arquiteturais de 100 mil parâmetros e
   400 KiB por modelo. Todo artefato é aberto e executado uma vez no ONNX Runtime; dimensões
   dinâmicas recebem um fallback pequeno e determinístico, e modelos fora desse padrão podem declarar
   `smoke_input_shapes` no manifesto sem exigir mudança na workflow;
4. a tag é `model-<nome>-<fingerprint16>`, onde o fingerprint cobre o hash do ONNX e o hash do
   manifesto. Assim a identidade da release representa exatamente o conjunto publicado;
5. cada release anexa apenas o `.onnx`, o `.json` e `SHA256SUMS.txt`. Não há binário Linux porque o
   executável ainda depende de OpenCV/ONNX Runtime instalados no sistema;
6. a publicação é idempotente: reexecuções verificam a tag e reenviam os mesmos assets com `--clobber`.
   Como a tag é endereçada pelo conteúdo, isso corrige upload parcial sem trocar o significado da release;
7. ONNX Runtime é obtido do pacote NuGet `Microsoft.ML.OnnxRuntime` 1.32.0 com sha256 pinado
   (`a9150bc2992cbbb6722070da9910e1ffa989a8bfc67bdd5bb8e745ca755641db`), não de uma tag mutável.

Nenhum secret próprio é necessário: a publicação usa o `GITHUB_TOKEN` automático do GitHub Actions com
`contents: write` apenas no job de release.

## Consequências

- Um modelo novo entra em produção por um commit normal que atualize `models/`; se a CI passar, a
  release aparece sem passo manual e sem editar a workflow.
- Um modelo grande demais, sem métricas ou com manifesto divergente falha antes da publicação.
- Corrigir apenas o manifesto gera uma release nova, porque o fingerprint inclui o manifesto.
- A CI não treina nem baixa dataset privado; ela valida o artefato submetido. Treinamento continua
  exigindo decisão explícita de dados e métricas no commit/PR.
- As dependências externas da workflow são poucas e pinadas: `actions/checkout`, `actions/cache`,
  pacotes APT do Ubuntu 24.04 e o pacote NuGet de ONNX Runtime com hash fixo.
