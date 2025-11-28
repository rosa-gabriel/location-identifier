import cv2
import numpy as np
import sys
import random

def gerar_cores_distintas(n):
    """
    Gera n cores bem distintas para melhor visualização.
    """
    random.seed(42)  # Para cores consistentes entre execuções
    cores = []
    for i in range(n):
        # Usar HSV para gerar cores bem espaçadas
        h = int(180 * i / n)
        cor_hsv = np.uint8([[[h, 255, 255]]])
        cor_bgr = cv2.cvtColor(cor_hsv, cv2.COLOR_HSV2BGR)[0][0]
        cores.append(tuple(map(int, cor_bgr)))
    return cores

def detectar_correspondencias(img1_path, img2_path, output_path='resultado.jpg'):
    """
    Detecta pontos de interesse em duas imagens e traça linhas entre correspondências.
    
    Args:
        img1_path: Caminho para a primeira imagem
        img2_path: Caminho para a segunda imagem
        output_path: Caminho para salvar a imagem resultante
    
    Returns:
        bool: True se as imagens correspondem ao mesmo local, False caso contrário
    """
    
    # Carregar as imagens
    img1 = cv2.imread(img1_path)
    img2 = cv2.imread(img2_path)
    
    if img1 is None or img2 is None:
        print("Erro: Não foi possível carregar as imagens.")
        return False
    
    # Converter para escala de cinza
    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
    
    # Inicializar o detector SIFT com mais pontos
    sift = cv2.SIFT_create()
    
    # Detectar pontos de interesse e calcular descritores
    print("Detectando pontos de interesse na imagem 1...")
    keypoints1, descriptors1 = sift.detectAndCompute(gray1, None)
    
    print("Detectando pontos de interesse na imagem 2...")
    keypoints2, descriptors2 = sift.detectAndCompute(gray2, None)
    
    print(f"Pontos detectados - Imagem 1: {len(keypoints1)}, Imagem 2: {len(keypoints2)}")
    
    # Fazer correspondência entre descritores usando BFMatcher
    bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
    matches = bf.knnMatch(descriptors1, descriptors2, k=2)
    
    # Aplicar teste de razão de Lowe com critério balanceado
    good_matches = []
    for match_pair in matches:
        if len(match_pair) == 2:
            m, n = match_pair
            # Critério balanceado: 0.7 para capturar boas correspondências sem muitos falsos positivos
            if m.distance < 0.7 * n.distance:
                good_matches.append(m)
    
    print(f"Correspondências após teste de Lowe: {len(good_matches)}")
    
    # Aplicar RANSAC para filtrar outliers geometricamente inconsistentes
    if len(good_matches) >= 4:
        src_pts = np.float32([keypoints1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        dst_pts = np.float32([keypoints2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        
        # RANSAC com threshold moderado
        M, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
        
        if mask is not None:
            # Filtrar apenas correspondências que são inliers do RANSAC
            matches_mask = mask.ravel().tolist()
            good_matches = [m for m, keep in zip(good_matches, matches_mask) if keep]
            print(f"Correspondências após RANSAC (geometricamente consistentes): {len(good_matches)}")
    
    # Filtrar por qualidade dos keypoints (usar response strength)
    match_qualities = []
    for match in good_matches:
        kp1 = keypoints1[match.queryIdx]
        kp2 = keypoints2[match.trainIdx]
        # Combinar: baixa distância + alta resposta dos keypoints
        quality = (kp1.response + kp2.response) / (match.distance + 1e-6)
        match_qualities.append((match, quality))
    
    # Ordenar por qualidade
    match_qualities.sort(key=lambda x: x[1], reverse=True)
    
    # Pegar as melhores correspondências
    max_matches = 40  # Aumentado para capturar mais correspondências boas
    best_matches = [m for m, q in match_qualities[:max_matches]]
    
    print(f"Exibindo as {len(best_matches)} melhores correspondências com alta confiança")
    
    # Mostrar estatísticas das distâncias
    if best_matches:
        distances = [m.distance for m in best_matches]
        print(f"Distância média: {np.mean(distances):.2f}")
        print(f"Distância mínima: {np.min(distances):.2f}")
        print(f"Distância máxima: {np.max(distances):.2f}")
    
    # Gerar cores distintas para cada correspondência
    cores = gerar_cores_distintas(len(best_matches))
    
    # Criar imagem combinada
    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]
    
    # Criar canvas com as duas imagens lado a lado
    max_height = max(h1, h2)
    img_combined = np.zeros((max_height, w1 + w2, 3), dtype=np.uint8)
    img_combined[:h1, :w1] = img1
    img_combined[:h2, w1:w1+w2] = img2
    
    # Desenhar linhas e pontos coloridos
    for idx, match in enumerate(best_matches):
        cor = cores[idx]
        
        # Obter coordenadas dos pontos
        pt1 = keypoints1[match.queryIdx].pt
        pt2 = keypoints2[match.trainIdx].pt
        
        # Converter para inteiros
        x1, y1 = int(pt1[0]), int(pt1[1])
        x2, y2 = int(pt2[0] + w1), int(pt2[1])
        
        # Desenhar linha conectando os pontos (mais espessa)
        cv2.line(img_combined, (x1, y1), (x2, y2), cor, 3)
        
        # Desenhar círculos sólidos nos pontos (maiores e mais visíveis)
        cv2.circle(img_combined, (x1, y1), 8, cor, -1)
        cv2.circle(img_combined, (x1, y1), 9, (255, 255, 255), 2)
        
        cv2.circle(img_combined, (x2, y2), 8, cor, -1)
        cv2.circle(img_combined, (x2, y2), 9, (255, 255, 255), 2)
        
        # Adicionar número nas correspondências para facilitar identificação
        cv2.putText(img_combined, str(idx+1), (x1-5, y1-10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(img_combined, str(idx+1), (x2-5, y2-10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)
    
    # Desenhar uma linha vertical separando as duas imagens
    cv2.line(img_combined, (w1, 0), (w1, max_height), (100, 100, 100), 3)
    
    # Adicionar texto informativo com fundo
    texto_info = f"Correspondencias de alta confianca: {len(best_matches)}"
    
    # Fundo preto para o texto
    (text_width, text_height), _ = cv2.getTextSize(texto_info, cv2.FONT_HERSHEY_SIMPLEX, 1, 2)
    cv2.rectangle(img_combined, (5, 5), (text_width + 15, text_height + 25), (0, 0, 0), -1)
    
    cv2.putText(img_combined, texto_info, (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
    
    # Salvar resultado
    cv2.imwrite(output_path, img_combined)
    print(f"Imagem com correspondências salva: {output_path}")
    
    # Salvar versões individuais com pontos coloridos
    img1_colored = img1.copy()
    img2_colored = img2.copy()
    
    for idx, match in enumerate(best_matches):
        cor = cores[idx]
        
        pt1 = keypoints1[match.queryIdx].pt
        pt2 = keypoints2[match.trainIdx].pt
        
        x1, y1 = int(pt1[0]), int(pt1[1])
        x2, y2 = int(pt2[0]), int(pt2[1])
        
        cv2.circle(img1_colored, (x1, y1), 8, cor, -1)
        cv2.circle(img1_colored, (x1, y1), 9, (255, 255, 255), 2)
        cv2.putText(img1_colored, str(idx+1), (x1-5, y1-10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)
        
        cv2.circle(img2_colored, (x2, y2), 8, cor, -1)
        cv2.circle(img2_colored, (x2, y2), 9, (255, 255, 255), 2)
        cv2.putText(img2_colored, str(idx+1), (x2-5, y2-10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)
    
    cv2.imwrite('imagem1_pontos.jpg', img1_colored)
    cv2.imwrite('imagem2_pontos.jpg', img2_colored)
    print("Imagens com pontos salvos: imagem1_pontos.jpg e imagem2_pontos.jpg")
    
    # Determinar se as imagens correspondem ao mesmo local
    MIN_MATCH_COUNT = 10  # Balanceado para capturar correspondências reais
    is_same_location = len(best_matches) >= MIN_MATCH_COUNT
    
    if is_same_location:
        print(f"\n✓ RESULTADO: As imagens correspondem ao MESMO LOCAL")
        print(f"  {len(best_matches)} correspondências de alta confiança detectadas")
    else:
        print(f"\n✗ RESULTADO: As imagens parecem ser de LOCAIS DIFERENTES")
        print(f"  Apenas {len(best_matches)} correspondências confiáveis encontradas")
    
    return is_same_location


def main():
    """
    Função principal para executar o script via linha de comando.
    """
    if len(sys.argv) < 3:
        print("Uso: python script.py <imagem1> <imagem2> [imagem_saida]")
        print("\nExemplo:")
        print("  python script.py foto1.jpg foto2.jpg resultado.jpg")
        print("\nO script agora usa filtros rigorosos para mostrar apenas")
        print("correspondências de ALTA CONFIANÇA, removendo falsos positivos.")
        sys.exit(1)
    
    img1_path = sys.argv[1]
    img2_path = sys.argv[2]
    output_path = sys.argv[3] if len(sys.argv) > 3 else 'resultado.jpg'
    
    print("=" * 60)
    print("DETECTOR DE CORRESPONDÊNCIA ENTRE IMAGENS")
    print("Com filtros rigorosos para alta precisão")
    print("=" * 60)
    print(f"\nImagem 1: {img1_path}")
    print(f"Imagem 2: {img2_path}")
    print(f"Saída: {output_path}\n")
    
    detectar_correspondencias(img1_path, img2_path, output_path)
    
    print("\n" + "=" * 60)
    print("PROCESSAMENTO CONCLUÍDO")
    print("=" * 60)


if __name__ == "__main__":
    main()
