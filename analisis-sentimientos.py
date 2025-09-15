"""
NORMA ANGÉLICA SALCEDA SOLÓRZANO
Análisis de Sentimientos para Insights de Cliente
----------------------------------------------
Pipeline completo de NLP para analizar sentimientos en tuits
Automatización de identificación de issues críticos y percepciones
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import re
from datetime import datetime

# Librerías de NLP
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
import spacy
from textblob import TextBlob

nltk.download('vader_lexicon')
nltk.download('stopwords')
nltk.download('punkt')
nltk.download('wordnet')

# Configuración inicial
plt.style.use('default')
sns.set_palette("husl")
pd.set_option('display.max_colwidth', 100)

class AnalizadorSentimientos:
    def __init__(self):
        """Inicializar el analizador con todos los componentes necesarios"""
        self.sia = SentimentIntensityAnalyzer()
        self.stop_words = set(stopwords.words('spanish' if 'spanish' in stopwords.fileids() else 'english'))
        self.lemmatizer = WordNetLemmatizer()
        
        # Cargar modelo de spaCy
        try:
            self.nlp = spacy.load("es_core_news_sm" if 'es' in stopwords.fileids() else "en_core_web_sm")
        except:
            print("Modelo spaCy no encontrado. Instalar con: python -m spacy download es_core_news_sm")
            self.nlp = None
    
    def preprocesar_texto(self, texto):
        """Preprocesamiento completo del texto"""
        if pd.isna(texto):
            return ""
        
        # Limpieza básica
        texto = str(texto).lower()
        texto = re.sub(r'http\S+', '', texto)  # Remover URLs
        texto = re.sub(r'@\w+', '', texto)     # Remover menciones
        texto = re.sub(r'#', '', texto)        # Remover hashtags
        texto = re.sub(r'[^\w\s]', '', texto)  # Remover puntuación
        texto = re.sub(r'\d+', '', texto)      # Remover números
        
        # Tokenización y limpieza
        tokens = word_tokenize(texto)
        tokens = [token for token in tokens if token not in self.stop_words and len(token) > 2]
        tokens = [self.lemmatizer.lemmatize(token) for token in tokens]
        
        return ' '.join(tokens)
    
    def analizar_sentimiento_vader(self, texto):
        """Análisis de sentimiento usando VADER"""
        scores = self.sia.polarity_scores(texto)
        return scores
    
    def analizar_sentimiento_textblob(self, texto):
        """Análisis de sentimiento usando TextBlob"""
        analysis = TextBlob(texto)
        return analysis.sentiment.polarity
    
    def clasificar_sentimiento(self, compound_score):
        """Clasificar sentimiento basado en el score"""
        if compound_score >= 0.05:
            return "Positivo"
        elif compound_score <= -0.05:
            return "Negativo"
        else:
            return "Neutral"
    
    def extraer_temas_clave(self, textos, n_topics=10):
        """Extraer temas clave usando frecuencia de términos"""
        all_words = []
        for texto in textos:
            if self.nlp:
                doc = self.nlp(texto)
                # Extraer sustantivos y adjetivos como temas clave
                words = [token.text for token in doc if token.pos_ in ['NOUN', 'ADJ'] and len(token.text) > 3]
                all_words.extend(words)
            else:
                # Fallback simple
                words = texto.split()
                all_words.extend([word for word in words if len(word) > 3])
        
        word_freq = Counter(all_words)
        return word_freq.most_common(n_topics)
    
    def identificar_issues_criticos(self, df, threshold=-0.3):
        """Identificar issues críticos basados en sentimiento negativo"""
        issues_criticos = df[df['sentimiento_compound'] <= threshold]
        
        # Extraer temas de los issues críticos
        temas_criticos = self.extraer_temas_clave(issues_criticos['texto_limpio'].tolist())
        
        return issues_criticos, temas_criticos
    
    def generar_reporte(self, df, temas_criticos):
        """Generar reporte completo de análisis"""
        print("=" * 60)
        print("REPORTE DE ANÁLISIS DE SENTIMIENTOS")
        print("=" * 60)
        
        # Estadísticas básicas
        total_tuits = len(df)
        positivos = len(df[df['sentimiento'] == 'Positivo'])
        negativos = len(df[df['sentimiento'] == 'Negativo'])
        neutrales = len(df[df['sentimiento'] == 'Neutral'])
        
        print(f"\nESTADÍSTICAS GENERALES:")
        print(f"Total de tuits analizados: {total_tuits:,}")
        print(f"Tuits positivos: {positivos} ({positivos/total_tuits*100:.1f}%)")
        print(f"Tuits negativos: {negativos} ({negativos/total_tuits*100:.1f}%)")
        print(f"Tuits neutrales: {neutrales} ({neutrales/total_tuits*100:.1f}%)")
        
        # Issues críticos
        print(f"\nISSUES CRÍTICOS IDENTIFICADOS: {len(df[df['sentimiento_compound'] <= -0.3])}")
        
        # Temas clave negativos
        print(f"\nTEMAS CLAVE EN COMENTARIOS NEGATIVOS:")
        for tema, frecuencia in temas_criticos[:5]:
            print(f"   - {tema}: {frecuencia} menciones")
        
        # Sentimiento promedio
        avg_sentiment = df['sentimiento_compound'].mean()
        print(f"\nSENTIMIENTO PROMEDIO: {avg_sentiment:.3f}")
        print(f"   {'Positivo' if avg_sentiment > 0.05 else 'Negativo' if avg_sentiment < -0.05 else 'Neutral'}")
        
        return {
            'total_tuits': total_tuits,
            'positivos': positivos,
            'negativos': negativos,
            'neutrales': neutrales,
            'sentimiento_promedio': avg_sentiment,
            'temas_criticos': temas_criticos
        }

def visualizar_resultados(df, reporte):
    """Crear visualizaciones para el reporte"""
    # Configuración de estilo
    plt.style.use('default')
    colors = ['#28a745', '#dc3545', '#6c757d']  # Verde, rojo, gris
    
    fig = plt.figure(figsize=(16, 12))
    fig.suptitle('Dashboard de Análisis de Sentimientos', fontsize=16, fontweight='bold')
    
    # Definir la cuadrícula de subplots
    grid = plt.GridSpec(3, 2, figure=fig, hspace=0.3, wspace=0.3)
    
    # 1. Distribución de sentimientos (gráfico de pastel)
    ax1 = fig.add_subplot(grid[0, 0])
    counts = df['sentimiento'].value_counts()
    wedges, texts, autotexts = ax1.pie(counts.values, labels=counts.index, autopct='%1.1f%%', 
                                       startangle=90, colors=colors)
    ax1.set_title('Distribución de Sentimientos', fontweight='bold')
    
    # Mejorar estética del gráfico de pastel
    for autotext in autotexts:
        autotext.set_color('white')
        autotext.set_fontweight('bold')
    
    # 2. Evolución del sentimiento promedio (serie temporal)
    ax2 = fig.add_subplot(grid[0, 1])
    df['fecha_dt'] = pd.to_datetime(df['fecha'])
    sentiment_by_time = df.groupby(df['fecha_dt'].dt.date)['sentimiento_compound'].mean()
    
    ax2.plot(sentiment_by_time.index, sentiment_by_time.values, marker='o', linewidth=2, markersize=4)
    ax2.set_title('Evolución del Sentimiento Promedio', fontweight='bold')
    ax2.set_xlabel('Fecha')
    ax2.set_ylabel('Score de Sentimiento')
    ax2.grid(True, alpha=0.3)
    ax2.axhline(y=0, color='r', linestyle='--', alpha=0.5)
    
    # Rotar etiquetas de fecha para mejor legibilidad
    plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45)
    
    # 3. Temas más mencionados en comentarios negativos
    ax3 = fig.add_subplot(grid[1, 0])
    temas = dict(reporte['temas_criticos'][:8])
    
    # Ordenar por frecuencia (mayor a menor)
    temas_ordenados = {k: v for k, v in sorted(temas.items(), key=lambda item: item[1])}
    
    ax3.barh(list(temas_ordenados.keys()), list(temas_ordenados.values()), color='#dc3545')
    ax3.set_title('Temas más mencionados en comentarios negativos', fontweight='bold')
    ax3.set_xlabel('Frecuencia')
    
    # 4. Distribución de scores de sentimiento
    ax4 = fig.add_subplot(grid[1, 1])
    
    # Separar scores por categoría
    positivo_scores = df[df['sentimiento'] == 'Positivo']['sentimiento_compound']
    negativo_scores = df[df['sentimiento'] == 'Negativo']['sentimiento_compound']
    neutral_scores = df[df['sentimiento'] == 'Neutral']['sentimiento_compound']
    
    # Crear histograma con diferentes colores para cada categoría
    ax4.hist([positivo_scores, negativo_scores, neutral_scores], 
             bins=20, alpha=0.7, label=['Positivo', 'Negativo', 'Neutral'],
             color=['#28a745', '#dc3545', '#6c757d'], edgecolor='black')
    
    ax4.set_title('Distribución de Scores de Sentimiento', fontweight='bold')
    ax4.set_xlabel('Score de Sentimiento')
    ax4.set_ylabel('Frecuencia')
    ax4.axvline(x=0, color='r', linestyle='--', alpha=0.5)
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    # 5. Ejemplos de tweets por categoría (nuevo subplot)
    ax5 = fig.add_subplot(grid[2, :])
    ax5.axis('off')  # Ocultar ejes
    
    # Seleccionar ejemplos representativos de cada categoría, con manejo de ausencia
    def ejemplo_categoria(df, categoria):
        subset = df[df['sentimiento'] == categoria]
        if not subset.empty:
            return subset.iloc[0]['texto']
        else:
            return f"No hay ejemplos {categoria.lower()}s."

    positivo_ejemplo = ejemplo_categoria(df, 'Positivo')
    negativo_ejemplo = ejemplo_categoria(df, 'Negativo')
    neutral_ejemplo = ejemplo_categoria(df, 'Neutral')

    texto_ejemplos = (
        "EJEMPLOS DE TWEETS POR CATEGORÍA:\n\n"
        f"POSITIVO: \"{positivo_ejemplo}\"\n\n"
        f"NEGATIVO: \"{negativo_ejemplo}\"\n\n"
        f"NEUTRAL: \"{neutral_ejemplo}\""
    )

    ax5.text(0.02, 0.98, texto_ejemplos, transform=ax5.transAxes, fontsize=11,
             verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # Ajustar diseño
    plt.tight_layout(rect=[0, 0, 1, 0.96])  # Hacer espacio para el título
    
    # Guardar y mostrar
    output_path = 'analisis_sentimientos_dashboard.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Dashboard guardado como: {output_path}\nÁbrelo para ver los resultados.")
    plt.show()

# Función para generar datos de ejemplo más realistas
def generar_datos_ejemplo(n_samples=5000):
    """Generar datos de ejemplo más realistas con distribución balanceada"""
    np.random.seed(42)
    
    # Generar fechas
    fechas = pd.date_range('2024-01-01', periods=n_samples, freq='H')
    
    # Textos de ejemplo con diferentes sentimientos
    textos_positivos = [
        "Me encanta este producto, es increíble! La calidad superó mis expectativas",
        "Excelente experiencia de usuario, la interfaz es muy intuitiva",
        "Increíble atención, volveré a comprar sin duda. Muy recomendable",
        "Fantástico! Superó mis expectativas por completo",
        "Servicio excepcional, respondieron a todas mis preguntas rápidamente",
        "El mejor producto que he comprado en mucho tiempo, vale cada peso",
        "Entrega rápida y producto de alta calidad, estoy muy satisfecho",
        "Recomiendo totalmente este servicio, ha mejorado mi productividad",
        "Impresionado con la calidad, definitivamente supera a la competencia",
        "¡Qué maravilla! Funciona perfectamente y es muy fácil de usar"
    ]
    
    textos_negativos = [
        "No estoy satisfecho con el servicio al cliente, muy mala atención",
        "El peor producto que he comprado nunca, no funciona como se describe",
        "Problemas técnicos constantes, no funciona bien. No lo recomiendo",
        "Pésima calidad, se rompió después de solo dos usos",
        "Decepcionado con la compra, no cumple con lo prometido",
        "El tiempo de entrega fue mucho más largo de lo anunciado",
        "Me cobraron de más y ahora no responden mis reclamos",
        "El producto llegó dañado y no quieren responsabilizarse",
        "No vale el precio que pagué, calidad inferior a lo esperado",
        "Me arrepiento de esta compra, waste de money"
    ]
    
    textos_neutrales = [
        "El producto es aceptable, cumple su función básica",
        "Regular, esperaba más por el precio pagado. Podría mejorar",
        "Ni bueno ni malo, simplemente hace lo que debe hacer",
        "No tengo quejas pero tampoco es algo extraordinario",
        "Funciona como se espera, sin sorpresas positivas o negativas",
        "La entrega fue a tiempo, el producto es estándar",
        "No destacable pero cumple con su propósito",
        "Es exactamente lo que describe el anuncio, ni más ni menos",
        "Calidad promedio para el precio, nada del otro mundo",
        "Producto normal, similar a otros en el mercado"
    ]
    
    # Crear distribución balanceada (40% positivo, 30% negativo, 30% neutral)
    dist_positivo = int(n_samples * 0.4)
    dist_negativo = int(n_samples * 0.3)
    dist_neutral = n_samples - dist_positivo - dist_negativo
    
    textos = (
        np.random.choice(textos_positivos, dist_positivo).tolist() +
        np.random.choice(textos_negativos, dist_negativo).tolist() +
        np.random.choice(textos_neutrales, dist_neutral).tolist()
    )
    
    # Mezclar los textos
    np.random.shuffle(textos)
    
    # Crear DataFrame de ejemplo
    datos = {
        'fecha': np.random.choice(fechas, n_samples),
        'texto': textos,
        'usuario': [f'user_{i}' for i in range(n_samples)]
    }
    
    return pd.DataFrame(datos)

# Ejemplo de uso principal
def main():
    """Función principal del análisis"""
    print("Iniciando análisis de sentimientos...")
    
    # Inicializar analizador
    analizador = AnalizadorSentimientos()
    
    # Cargar datos (ejemplo - en la práctica cargarías tu CSV)
    # df = pd.read_csv('tuits.csv')
    
    # Crear datos de ejemplo más realistas
    df = generar_datos_ejemplo(5000)
    
    print(f"Procesando {len(df)} tuits...")
    
    # Preprocesamiento
    df['texto_limpio'] = df['texto'].apply(analizador.preprocesar_texto)
    
    # Análisis de sentimiento
    df['sentimiento_vader'] = df['texto_limpio'].apply(analizador.analizar_sentimiento_vader)
    df['sentimiento_compound'] = df['sentimiento_vader'].apply(lambda x: x['compound'])
    df['sentimiento'] = df['sentimiento_compound'].apply(analizador.clasificar_sentimiento)
    
    # Identificar issues críticos
    issues_criticos, temas_criticos = analizador.identificar_issues_criticos(df)
    
    # Generar reporte
    reporte = analizador.generar_reporte(df, temas_criticos)
    
    # Visualizar resultados
    visualizar_resultados(df, reporte)
    
# Ejecutar análisis si el script es principal
if __name__ == "__main__":
    main()