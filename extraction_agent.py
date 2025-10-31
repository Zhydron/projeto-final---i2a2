import streamlit as st
import os
import json
import pandas as pd
from dotenv import load_dotenv
import shutil 
import textwrap
import numpy as np
import io
from PIL import Image
from lxml import etree 

# --- IMPORTS DAS BIBLIOTECAS ---
# Instale com: pip install google-genai plotly easyocr pandas lxml python-dotenv
try:
    from google import genai
    from google.genai import types 
except ImportError:
    st.error("Biblioteca 'google-genai' não encontrada. Execute 'pip install google-genai' no seu terminal.")
    st.stop()

try:
    import plotly.express as px 
except ImportError:
    st.error("Biblioteca 'plotly' não encontrada. Execute 'pip install plotly' no seu terminal.")
    st.stop()

# Tenta carregar o EasyOCR (OCR_READER_GLOBAL é usado no MÓDULO 1)
try:
    import easyocr
    OCR_READER_GLOBAL = easyocr.Reader(['pt', 'en'])
except ImportError:
    st.warning("Biblioteca 'easyocr' não encontrada. O OCR será simulado.")
    OCR_READER_GLOBAL = None
except Exception as e:
    st.warning(f"Falha ao carregar EasyOCR. O OCR será simulado. Detalhe: {e}")
    OCR_READER_GLOBAL = None

# Carrega variáveis de ambiente (API Key)
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")


# =========================================================================
# === MÓDULO 1: FUNÇÕES DE BACKEND (EXTRAÇÃO DE DADOS LOCAIS) ===
# =========================================================================

def _read_tabular_data(file_path: str) -> pd.DataFrame:
    """
    Lê dados tabulares (CSV/XLSX) - Função interna. 
    Tenta múltiplas codificações (utf-8, cp1252) e delimitadores (comma, semicolon) para CSV.
    """
    file_extension = os.path.splitext(file_path)[1].lower()
    
    if file_extension == '.csv':
        # Sequência de tentativa: (Delimiter, Encoding)
        tentativas = [
            (',', 'utf-8'), 
            (';', 'utf-8'), 
            (',', 'cp1252'), 
            (';', 'cp1252')
        ]
        
        erro_final = None

        for delimiter, encoding in tentativas:
            try:
                # Tenta ler o CSV com a combinação atual
                df = pd.read_csv(file_path, encoding=encoding, sep=delimiter)
                
                # Se a leitura for bem-sucedida e o DataFrame não for trivialmente vazio, retorna
                if not df.empty and df.shape[1] > 1:
                    return df
                
            except Exception as e:
                # Armazena o último erro (em caso de falha em todas as tentativas)
                erro_final = e
                continue 
        
        # Se saiu do loop sem retornar, levanta um erro com a falha final
        if erro_final:
            raise ValueError(f"Não foi possível ler o CSV após 4 tentativas (codificação/delimitador). Erro final: {erro_final}")
        else:
            raise ValueError("O CSV foi lido, mas resultou em um DataFrame vazio ou de coluna única (tokenização incorreta).")


    elif file_extension == '.xlsx':
        try:
            df = pd.read_excel(file_path)
        except Exception as e:
            raise ValueError(f"Não foi possível ler o arquivo XLSX. Detalhe: {e}")
            
    else:
        raise ValueError("Formato tabular não reconhecido.") 
        
    return df

# No arquivo extraction_agent.py (dentro do MÓDULO 1)

def _extract_from_tabular_data(file_path: str) -> str:
    """Extrai e formata dados tabulares para o LLM, enviando a tabela completa ou uma amostra representativa."""
    df = _read_tabular_data(file_path)
    
    # Define um limite seguro para evitar estourar o contexto do LLM com arquivos gigantes.
    MAX_ROWS = 500
    
    if len(df) > MAX_ROWS:
        # Se for muito grande, envia uma amostra mais completa: head + tail
        # Concatenamos as primeiras e últimas 250 linhas
        df_sample = pd.concat([df.head(MAX_ROWS // 2), df.tail(MAX_ROWS // 2)]).to_string()
        summary = f"""
        DADOS TABULARES - HEADERS: {list(df.columns)}.
        TOTAL DE LINHAS NO ARQUIVO: {len(df)}.
        AMOSTRA ENVIADA (PRIMEIRAS E ÚLTIMAS {MAX_ROWS // 2} LINHAS DE CADA):
        {df_sample}
        """
    else:
        # Se for pequeno o suficiente, envia o DataFrame completo
        summary = f"""
        DADOS TABULARES - HEADERS: {list(df.columns)}. 
        TOTAL DE LINHAS NO ARQUIVO: {len(df)}.
        DADOS COMPLETOS:
        {df.to_string()}
        """
        
    return summary

def _get_image_from_file_path(file_path: str) -> np.array:
    """Carrega uma imagem ou a primeira página de um PDF para o formato numpy."""
    return np.array(Image.open(file_path).convert('RGB'))

def _run_ocr(file_path: str) -> str:
    """Roda o OCR e concatena todo o texto reconhecido."""
    
    if OCR_READER_GLOBAL is None:
        # SIMULAÇÃO se EasyOCR não estiver disponível/instalado
        return "SIMULAÇÃO OCR: CNPJ 00.000.000/0001-00 NOME DA EMPRESA LTDA Data 2023-11-15 Valor Total R$ 150,00 Item 1 PC Monitor Qtd 2 Vlr Un R$ 50,00 CFOP 5102 CST 00"

    try:
        img_array = _get_image_from_file_path(file_path)
        results = OCR_READER_GLOBAL.readtext(img_array, detail=0)
        return "\n".join(results)
    except Exception as e:
        return f"ERRO CRÍTICO NO OCR: Não foi possível processar o arquivo. Detalhe: {e}"


def _extract_from_xml_fiscal(file_path: str) -> str:
    """Extrai dados fiscais de XMLs (NFe/CTe) usando lxml."""
    try:
        parser = etree.XMLParser(recover=True, encoding='iso-8859-1')
        tree = etree.parse(file_path, parser)
        root = tree.getroot()
        
        namespace = root.tag.split('}')[0].strip('{')
        ns = {'nfe': namespace}
        
        def safe_xpath(path, default="N/A"):
            node = root.find(path, ns)
            text = node.text.strip() if node is not None and node.text is not None else default
            return text
        
        emitente_cnpj = safe_xpath('.//nfe:CNPJ')
        emitente_nome = safe_xpath('.//nfe:xNome')
        total_nota = safe_xpath('.//nfe:ICMSTot/nfe:vNF')
        
        # Tenta encontrar a data de emissão (dhEmi ou dEmi)
        data_emissao = safe_xpath('.//nfe:dhEmi', default=safe_xpath('.//nfe:dEmi'))
        if len(data_emissao) >= 10:
            data_emissao = data_emissao[:10] # Pega apenas a parte da data
        else:
            data_emissao = "N/A" # Se não conseguir formatar

        item_data = []
        for det in root.findall('.//nfe:det', ns):
            prod = det.find('nfe:prod', ns)
            if prod is not None:
                item_desc = prod.find('nfe:xProd', ns).text if prod.find('nfe:xProd', ns) is not None else "N/A"
                item_qtd = prod.find('nfe:qCom', ns).text if prod.find('nfe:qCom', ns) is not None else "0"
                item_valor = prod.find('nfe:vProd', ns).text if prod.find('nfe:vProd', ns) is not None else "0.00"

                item_data.append(
                    f"Descrição: {item_desc}, Qtd: {item_qtd}, Valor: {item_valor}"
                )
                
        items_summary = "\n- ".join(item_data)
        if items_summary:
            items_summary = "\n- " + items_summary
        
        return f"""
        TIPO: DOCUMENTO FISCAL XML (PROCESSADO POR LXML)
        EMITENTE: {emitente_nome} (CNPJ: {emitente_cnpj})
        DATA DE EMISSÃO: {data_emissao}
        VALOR TOTAL DA NOTA: R$ {total_nota}
        ITENS ENCONTRADOS ({len(item_data)}): {items_summary}
        """
        
    except etree.XMLSyntaxError as e:
        return f"ERRO CRÍTICO NO XML PARSING: Arquivo não é um XML válido. Detalhe: {e}"
    except Exception as e:
        return f"ERRO XML GERAL: Não foi possível ler o arquivo. Detalhe: {e}"

# --- Funções de Roteamento e Consolidação ---

def _get_file_extraction_route(file_path: str) -> str:
    """Função auxiliar para determinar a rota de extração (XML, OCR ou Tabela)."""
    file_extension = os.path.splitext(file_path)[1].lower()
    if file_extension == '.xml':
        return 'XML'
    elif file_extension in ['.csv', '.xlsx']:
        return 'TABULAR'
    elif file_extension in ['.pdf', '.jpg', '.jpeg', '.png']:
        return 'OCR'
    return 'UNSUPPORTED'

def consolidate_files(file_paths: list) -> str:
    """
    Processa uma lista de arquivos, extrai o conteúdo e concatena o resultado.
    """
    consolidated_context = []
    
    for i, file_path in enumerate(file_paths):
        route = _get_file_extraction_route(file_path)
        file_name = os.path.basename(file_path)
        extracted_content = ""
        
        try:
            if route == 'XML':
                extracted_content = _extract_from_xml_fiscal(file_path)
            elif route == 'TABULAR':
                extracted_content = _extract_from_tabular_data(file_path)
            elif route == 'OCR':
                extracted_content = _run_ocr(file_path)
            else:
                extracted_content = f"ARQUIVO IGNORADO: Formato não suportado ({route})."
        
        except Exception as e:
            extracted_content = f"ERRO DE EXTRAÇÃO NO ARQUIVO: {file_name}. Detalhe: {e}"

        consolidated_context.append(f"\n\n--- INÍCIO DO ARQUIVO {i+1}: {file_name} (ROTA: {route}) ---\n{extracted_content}\n--- FIM DO ARQUIVO {i+1} ---")

    return "\n".join(consolidated_context)

def extraction_router(file_paths: list, user_question: str) -> str:
    """Roteador principal que inicia a consolidação."""
    return consolidate_files(file_paths)


# =========================================================================
# === MÓDULO 2: FUNÇÕES DE BACKEND (CLIENTE GEMINI REAL) ===
# =========================================================================

def _call_gemini_api(prompt: str, temperature: float = 0.0, max_tokens: int = 4096) -> str:
    """
    Chama a API do Gemini com tratamento de erro robusto (V1.0 GenAI).
    O max_tokens é ajustado para 4096 para permitir JSONs grandes.
    """
    
    if not GEMINI_API_KEY:
        return "Erro: GEMINI_API_KEY não configurada no .env. Por favor, adicione sua chave e tente novamente."
    
    try:
        # Inicializa o cliente com a chave da API
        client = genai.Client(api_key=GEMINI_API_KEY)
        
        # Passando o prompt como lista para a maior compatibilidade
        contents_list = [prompt]
        
        # O parâmetro 'request_options' foi removido
        response = client.models.generate_content(
            model='gemini-2.5-flash',
            contents=contents_list, 
            config=types.GenerateContentConfig(
                temperature=temperature,
                max_output_tokens=max_tokens # Usando 4096
            )
        )
        
        # --- Lógica de Tratamento de Resposta (Mitigação de NoneType) ---
        if response is None:
            return "Erro na Chamada da API: A resposta do modelo foi 'None' (Nula)."
            
        if response.prompt_feedback and response.prompt_feedback.block_reason:
            return f"ERRO DE SEGURANÇA (Prompt): O prompt foi bloqueado. Razão: {response.prompt_feedback.block_reason.name}"

        if hasattr(response, 'text'):
            return response.text
            
        if response.candidates and response.candidates[0].finish_reason:
             block_reason = response.candidates[0].finish_reason.name
             if block_reason != "STOP": 
                 return f"ERRO DE SEGURANÇA/BLOQUEIO (Output): O modelo bloqueou a resposta. Razão: {block_reason}"

        return "Erro na Chamada da API: A resposta do modelo foi vazia (sem 'text' ou 'candidates' válidos)."
        
    except Exception as e:
        # Se cair aqui, a biblioteca falhou.
        return f"Erro na Chamada da API do Gemini (Exceção: {e}). \n\n**O PROBLEMA É NO AMBIENTE/BIBLIOTECA google-genai ao tentar processar o I/O.**"


def _extract_json_from_text(text: str) -> str:
    """Função para limpar e extrair apenas o objeto JSON."""
    try:
        start = text.find('{')
        end = text.rfind('}')
        if start != -1 and end != -1:
            return text[start:end+1]
        
        text_cleaned = text.replace("```json", "").replace("```", "").strip()
        return text_cleaned
    except Exception:
        return text 

def ask_gemini_for_extraction(raw_extracted_text: str, user_question: str) -> dict:
    """
    Envia texto bruto (XML, OCR ou Tabela) ao Gemini e solicita a extração 
    e estruturação dos dados fiscais em JSON.
    """
    system_prompt = textwrap.dedent("""
    Você é um AGENTE EXTRATOR DE DADOS FISCAIS. Analise o 'TEXTO BRUTO EXTRAÍDO'
    que pode ser o CONTEÚDO CONSOLIDADO de múltiplos documentos. 
    Cruze as informações e retorne SOMENTE o JSON no formato solicitado.
    
    INSTRUÇÃO CRÍTICA PARA SOMAS: Ao responder perguntas que exigem agregação (soma, média, ranking, etc.),
    você DEVE cruzar e somar os valores de *todos* os documentos e *todos* os itens na seção 'TEXTO BRUTO EXTRAÍDO', 
    não apenas o primeiro item ou a primeira nota. Use o campo totais.valor_total_nota para o valor total da NOTA.

    FORMATO JSON OBRIGATÓRIO:
    {
      "documento_data": "YYYY-MM-DD", // EXIGIR A DATA DO DOCUMENTO NO FORMATO PADRÃO!
      "emitente": {"nome": "...", "cnpj": "...", "endereco": "..."},
      "destinatario": {"nome": "...", "cnpj_cpf": "..."},
      "itens": [
        {"descricao": "...", "quantidade": 0, "valor_unitario": 0.0}
      ],
      "totais": {"valor_total_nota": 0.0, "total_icms": 0.0, "total_ipi": 0.0},
      "status": "Extração concluída com sucesso.",
      "explain": "Responda à PERGUNTA DO USUÁRIO usando os dados extraídos. Inclua somas ou comparações se solicitado."
    }
    """)

    prompt = f"{system_prompt}\n\nTEXTO BRUTO EXTRAÍDO:\n{raw_extracted_text}\n\nPERGUNTA DO USUÁRIO: {user_question}"
    
    text_out = _call_gemini_api(prompt, temperature=0.0, max_tokens=4096) 

    try:
        if text_out.startswith("Erro:") or text_out.startswith("ERRO"):
             return {"action": "error", "params": {}, "explain": text_out}
        
        json_text = _extract_json_from_text(text_out)
        action_obj = json.loads(json_text)
        
        action_obj['action'] = 'extracted_data' 
        return action_obj
        
    except Exception as e:
        return {"action": "error", "params": {}, "explain": f"ERRO CRÍTICO NO PARSING JSON. Resposta Bruta: {text_out[:200]}... Detalhes: {e}"}


# =========================================================================
# === MÓDULO 3: FUNÇÕES DE VISUALIZAÇÃO (STREAMLIT/PLOTLY) ===
# =========================================================================

def _create_visualizations(extraction_json_response: dict):
    """Gera e exibe gráficos de histograma e barras com Plotly."""
    
    st.subheader("📊 Visualização de Dados Fiscais")
    
    itens_data = extraction_json_response.get('itens', [])
    
    if not itens_data:
        st.info("Nenhum item encontrado para gerar gráficos. Faça upload de documentos com itens.")
        return

    try:
        itens_df = pd.DataFrame(itens_data)
        
        # Converte colunas para numérico, tratando erros
        for col in ['quantidade', 'valor_unitario']:
            if col in itens_df.columns:
                itens_df[col] = pd.to_numeric(itens_df[col], errors='coerce').fillna(0) # Preenche NaNs com 0 para evitar erros
        
        # Remove linhas onde valor_unitario é 0 ou NaN após conversão
        itens_df_clean = itens_df[itens_df['valor_unitario'] > 0].copy()
        
        # 1. Histograma de Valor Unitário (Itens)
        if not itens_df_clean.empty and 'valor_unitario' in itens_df_clean.columns:
            fig_hist = px.histogram(
                itens_df_clean, 
                x='valor_unitario', 
                title='Distribuição de Preços Unitários dos Itens',
                labels={'valor_unitario': 'Valor Unitário (R$)', 'count': 'Contagem de Itens'},
                template="plotly_white"
            )
            st.plotly_chart(fig_hist, use_container_width=True)

        # 2. Gráfico de Barras de Top Itens por Quantidade
        if not itens_df.empty and 'quantidade' in itens_df.columns and 'descricao' in itens_df.columns:
            # Agrupa e soma as quantidades, depois pega os top 10
            top_itens = itens_df.groupby('descricao')['quantidade'].sum().nlargest(10).reset_index()
            
            if not top_itens.empty:
                fig_bar = px.bar(
                    top_itens,
                    x='descricao',
                    y='quantidade',
                    title='Top 10 Itens por Quantidade Total',
                    labels={'descricao': 'Descrição do Item', 'quantidade': 'Quantidade Total'},
                    template="plotly_white"
                )
                st.plotly_chart(fig_bar, use_container_width=True)

    except Exception as e:
        st.warning(f"Não foi possível gerar os gráficos. Detalhe: {e}")


# =========================================================================
# === INTERFACE STREAMLIT (CORPO PRINCIPAL) ===
# =========================================================================

st.set_page_config(layout="wide", page_title="Agente Extrator Fiscal Gemini (Consolidado)")

st.title("🤖 Agente Autônomo para Extração e Consolidação Fiscal")
st.markdown("Faça o **upload de múltiplos documentos** (XML, PDF, Imagem, Planilhas) para consolidar dados e fazer perguntas cruzadas.")

TEMP_DIR = "temp_uploads"

# --- Inicialização de Variáveis de Sessão ---
if 'uploaded_file_paths' not in st.session_state:
    st.session_state.uploaded_file_paths = []
if 'extraction_result' not in st.session_state:
    st.session_state.extraction_result = None

# Garante que o diretório temporário exista
os.makedirs(TEMP_DIR, exist_ok=True)

# --- FUNÇÃO AUXILIAR DE SALVAMENTO ---
def save_uploaded_file(uploaded_file):
    """Salva o arquivo de upload e retorna o caminho."""
    file_path = os.path.join(TEMP_DIR, uploaded_file.name)
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return file_path


# --- SIDEBAR PARA MULTI-UPLOAD DE ARQUIVOS ---
st.sidebar.header("Upload dos Documentos (Multi-Seleção)")

uploaded_files = st.sidebar.file_uploader(
    "Escolha um ou mais arquivos fiscais (.xml, .pdf, .jpg, .jpeg, .png, .csv, .xlsx)",
    type=["xml", "pdf", "jpg", "jpeg", "png", "csv", "xlsx"],
    accept_multiple_files=True
)

if not uploaded_files:
    st.session_state.uploaded_file_paths = []
    st.sidebar.info("Aguardando upload de arquivos.")
else:
    file_paths = []
    for uploaded_file in uploaded_files:
        try:
            file_path = save_uploaded_file(uploaded_file)
            file_paths.append(file_path)
        except Exception as e:
            st.sidebar.error(f"Falha ao salvar o arquivo {uploaded_file.name}: {e}")
    
    st.session_state.uploaded_file_paths = file_paths
    st.sidebar.success(f"{len(uploaded_files)} arquivo(s) carregado(s) e pronto(s) para consolidação.")


# --- LÓGICA DE INTERAÇÃO PRINCIPAL ---

if st.session_state.uploaded_file_paths:
    
    st.markdown(f"**Arquivos Carregados:** {len(st.session_state.uploaded_file_paths)}")
    
    user_question = st.text_input(
        "Qual informação você deseja extrair e/ou cruzar entre estes documentos?",
        placeholder="Ex: Qual o valor total das notas XML e como os itens da planilha se relacionam aos cabeçalhos?"
    )

    if st.button("Analisar Documentos Consolidados", type="primary") and user_question:
        
        # 1. Roteamento e Consolidação
        with st.spinner(f"1/2: Roteando e Consolidando {len(st.session_state.uploaded_file_paths)} arquivo(s)..."):
            try:
                raw_extracted_text = extraction_router(
                    st.session_state.uploaded_file_paths, 
                    user_question
                )
                
                if raw_extracted_text.startswith("ERRO"):
                    st.error(f"Falha na Extração Bruta/Consolidação: {raw_extracted_text}")
                    st.stop()

            except Exception as e:
                st.error(f"Erro no Roteador/Consolidador: {e}")
                st.stop()
        
        st.markdown("---")

        # 2. Estruturação via NLP (Gemini - CHAMADA REAL)
        with st.spinner("2/2: Estruturando os dados consolidados via NLP (Gemini)..."):
            try:
                extraction_json_response = ask_gemini_for_extraction(raw_extracted_text, user_question)

            except Exception as e:
                st.error(f"Erro na Chamada do Gemini: {e}")
                st.stop()
        
        # 3. Processamento e Exibição do Resultado
        if extraction_json_response.get('action') == 'error':
            st.error(f"Erro do Agente: {extraction_json_response.get('explain', 'Erro desconhecido.')}")
            
            with st.expander("Ver Texto Bruto Consolidado (Debug)"):
                st.code(raw_extracted_text)
        
        # No arquivo extraction_agent.py (cerca da linha 496, no corpo principal do Streamlit)

        elif extraction_json_response.get('action') == 'extracted_data':
            
            st.subheader("✅ Extração e Consolidação Concluída")
            
            # --- RECÁLCULO DE AGREGADOS COM PYTHON/PANDAS (Correção do erro de soma do LLM) ---
            total_calculado_pandas = 0.0
            itens_consolidados = extraction_json_response.get('itens', [])
            
            # FIX: Inicializa a variável para evitar o NameError
            valor_formatado = "R$ 0,00"
            
            if itens_consolidados:
                try:
                    df_itens_calculo = pd.DataFrame(itens_consolidados)
                    # Garante que as colunas são numéricas
                    df_itens_calculo['quantidade'] = pd.to_numeric(df_itens_calculo['quantidade'], errors='coerce').fillna(0)
                    df_itens_calculo['valor_unitario'] = pd.to_numeric(df_itens_calculo['valor_unitario'], errors='coerce').fillna(0)
                    
                    # Calcula o valor total de cada item e depois a soma de tudo
                    df_itens_calculo['valor_total_item'] = df_itens_calculo['quantidade'] * df_itens_calculo['valor_unitario']
                    total_calculado_pandas = df_itens_calculo['valor_total_item'].sum()
                except Exception:
                    # Em caso de erro, usa o valor que o Gemini forneceu (menos preciso)
                    total_calculado_pandas = extraction_json_response.get('totais', {}).get('valor_total_nota', 0.0)

            # --- FIM DO RECÁLCULO ---
            
            # 1. Resumo Amigável (Explicação do Agente)
            explain_text = extraction_json_response.get('explain', 'Dados extraídos, consolidados e estruturados com sucesso.')
            
            # Adiciona o valor CORRIGIDO à explicação
            if total_calculado_pandas > 0:
                 valor_formatado = f"R$ {total_calculado_pandas:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")
                 explain_text = f"O agente respondeu: {explain_text}\n\n**CÁLCULO CORRIGIDO PELO PYTHON/PANDAS:** O valor total consolidado exato dos itens é de **{valor_formatado}**."
            
            st.info(explain_text)


            # 2. Informações Fiscais Principais
            data_dict = {}
            if 'documento_data' in extraction_json_response:
                data_dict['Data do Documento (Último/Consolidado)'] = extraction_json_response['documento_data']
            data_dict.update({f"Emitente {k.capitalize()} (Dominante)": v for k, v in extraction_json_response.get('emitente', {}).items()})
            data_dict.update({f"Destinatário {k.capitalize()} (Dominante)": v for k, v in extraction_json_response.get('destinatario', {}).items()})
            
            # Exibe o valor calculado por Python
            data_dict['Valor Total Consolidado (Cálculo Python)'] = valor_formatado # AGORA FUNCIONA SEMPRE
            
            # Exibe os totais que o Gemini tentou extrair (para debug)
            gemini_totais = extraction_json_response.get('totais', {})
            if gemini_totais.get('valor_total_nota') is not None:
                 # Usa o valor total_calculado_pandas, se for o caso
                 valor_gemini_formatado = f"R$ {gemini_totais['valor_total_nota']:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")
                 data_dict['Valor Total (Extraído pelo Gemini - PODE SER INCORRETO)'] = valor_gemini_formatado
            
            
            if data_dict:
                st.markdown("**Informações Fiscais Principais (Consolidadas):**")
                df_summary = pd.DataFrame(list(data_dict.items()), columns=['Campo', 'Valor'])
                st.dataframe(df_summary, hide_index=True, use_container_width=True)

            # 3. Tabela de Itens (se houver)
            itens = extraction_json_response.get('itens')
            if itens and isinstance(itens, list) and len(itens) > 0:
                st.markdown("**Itens/Detalhes (Consolidados):**")
                df_itens = pd.DataFrame(itens)
                st.dataframe(df_itens, hide_index=True, use_container_width=True)
            
            # 4. Visualização
            _create_visualizations(extraction_json_response)
            
            # 5. Exibir o JSON Bruto (Para validação)
            with st.expander("Ver JSON Bruto (Resposta do Gemini)"):
                 st.json(extraction_json_response)
        
        else:
             st.error("Resposta do Gemini em formato inesperado.")