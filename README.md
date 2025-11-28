# Detector de Correspondência entre Imagens

## 📋 Descrição

Este projeto implementa um sistema de visão computacional capaz de identificar se duas fotografias foram tiradas no mesmo local. Utilizando algoritmos avançados de detecção de características e correspondência de pontos, o sistema analisa similaridades estruturais entre imagens e determina com alta precisão se elas representam o mesmo ambiente.

## 🎯 Objetivo

Desenvolver uma ferramenta automatizada para comparação de imagens que possa ser aplicada em diversas áreas, como:
- Verificação de autenticidade de locais
- Reconhecimento de lugares em fotografias
- Análise forense de imagens
- Sistemas de navegação visual

## 🔧 Tecnologias Utilizadas

- **Python 3.x**
- **OpenCV (cv2)** - Biblioteca de visão computacional
- **NumPy** - Processamento numérico e matricial
- **SIFT (Scale-Invariant Feature Transform)** - Detecção de características

## 📚 Fundamentação Teórica

### Algoritmo SIFT

O SIFT é um algoritmo de detecção de características invariantes a escala e rotação, ideal para reconhecimento de objetos e correspondência entre imagens. Ele identifica pontos de interesse (keypoints) e gera descritores únicos para cada um.

### Teste de Razão de Lowe

Filtro que compara a distância entre a melhor e a segunda melhor correspondência. Uma razão de 0.7 é utilizada para garantir correspondências de alta qualidade.

### RANSAC (Random Sample Consensus)

Algoritmo robusto para estimativa de transformações geométricas, eliminando outliers e mantendo apenas correspondências geometricamente consistentes.

## ⚙️ Funcionamento do Sistema

1. **Carregamento das Imagens**: Leitura e conversão para escala de cinza
2. **Detecção de Pontos de Interesse**: Uso do algoritmo SIFT
3. **Correspondência de Descritores**: Matching entre pontos das duas imagens
4. **Filtragem por Qualidade**:
   - Teste de razão de Lowe (threshold: 0.7)
   - Validação geométrica com RANSAC
   - Seleção por qualidade de resposta dos keypoints
5. **Análise e Decisão**: Classificação baseada no número de correspondências válidas
6. **Visualização**: Geração de imagens com linhas coloridas conectando pontos correspondentes

## 📦 Instalação

### Pré-requisitos

```bash
pip install opencv-contrib-python numpy
```

### Verificação da Instalação

```python
import cv2
import numpy as np
print(f"OpenCV versão: {cv2.__version__}")
print(f"NumPy versão: {np.__version__}")
```

## 🚀 Como Usar

### Linha de Comando

```bash
python script.py <imagem1> <imagem2> [imagem_saida]
```

### Exemplos

```bash
# Exemplo básico
python script.py foto1.jpg foto2.jpg

# Com nome customizado para saída
python script.py parque_verao.jpg parque_inverno.jpg resultado_parque.jpg
```

### Uso Programático

```python
from script import detectar_correspondencias

# Retorna True se as imagens são do mesmo local
mesmo_lugar = detectar_correspondencias('imagem1.jpg', 'imagem2.jpg', 'resultado.jpg')

if mesmo_lugar:
    print("As imagens são do mesmo local!")
else:
    print("As imagens são de locais diferentes.")
```

## 📊 Saídas Geradas

O sistema gera três arquivos de saída:

1. **resultado.jpg**: Imagens lado a lado com linhas coloridas conectando pontos correspondentes
2. **imagem1_pontos.jpg**: Primeira imagem com pontos de interesse destacados
3. **imagem2_pontos.jpg**: Segunda imagem com pontos de interesse destacados

### Elementos Visuais

- **Linhas coloridas**: Conectam pontos correspondentes entre as imagens
- **Círculos numerados**: Marcam cada ponto de interesse
- **Cores distintas**: Cada correspondência possui uma cor única
- **Contador**: Mostra o número total de correspondências de alta confiança

## 🎨 Características do Código

### Filtros Implementados

- **Threshold de Lowe**: 0.7 para balancear precisão e recall
- **RANSAC**: Threshold de 5.0 pixels para consistência geométrica
- **Limite de correspondências**: Exibe até 40 melhores matches
- **Critério mínimo**: 10 correspondências para confirmar mesmo local

### Geração de Cores

Sistema de cores baseado em HSV para máxima distinção visual entre correspondências, garantindo fácil identificação de cada par de pontos.

## 📈 Métricas e Estatísticas

O sistema exibe:
- Número de pontos detectados em cada imagem
- Correspondências após cada etapa de filtragem
- Estatísticas de distância (média, mínima, máxima)
- Classificação final (mesmo local ou não)

## 🔍 Casos de Uso Testados

✅ **Funciona bem com:**
- Mesmo local em diferentes ângulos
- Variações de iluminação
- Mudanças sazonais
- Zoom e enquadramentos diferentes

❌ **Limitações:**
- Imagens muito desfocadas
- Mudanças estruturais significativas no local
- Ausência de características distintivas
- Imagens com muito ruído
