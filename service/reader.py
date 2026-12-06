from pdfminer.pdfinterp import PDFResourceManager, PDFPageInterpreter
from pdfminer.converter import TextConverter
from pdfminer.layout import LAParams
from pdfminer.pdfpage import PDFPage
from io import BytesIO, StringIO
from urllib.request import urlopen, Request
import re, gc
class Reader:
    def reader(self, file):
        file_bytes = urlopen(Request(file, headers={'User-Agent': 'Mozilla/5.0'})).read()
        text = self.extract_pdf_pdfminer(file_bytes, url=True)
        return text

    def reader_chat(self, file):
        # file_bytes = urlopen(Request(file, headers={'User-Agent': 'Mozilla/5.0'})).read()
        text = self.extract_pdf_pdfminer(file, url=True)
        return text

    def extract_pdf_pdfminer(self, pdf_file, url=False):
        """
                :param pdf_file: PDF file
                :param url: Link input
                :return: Extracted text from PDF file
                """
        laparams = LAParams()  # (line_margin=0.1)
        # laparams.char_margin = float(50)
        per_hal = []
        if url:
            with BytesIO(pdf_file) as fp, StringIO() as output_string:
                rsrcmgr = PDFResourceManager()
                device = TextConverter(rsrcmgr, output_string, laparams=laparams)
                interpreter = PDFPageInterpreter(rsrcmgr, device)
                for page in PDFPage.get_pages(fp, check_extractable=False, ):
                    interpreter.process_page(page)
                text = output_string.getvalue()
                text = str(re.sub(r'[^\x00-\x7F“”]+', ' ', text))
                gc.collect()
                return text
        else:
            with open(pdf_file, "rb") as fp, StringIO() as output_string:
                rsrcmgr = PDFResourceManager()
                device = TextConverter(rsrcmgr, output_string, laparams=laparams)
                interpreter = PDFPageInterpreter(rsrcmgr, device)
                try:
                    for page in PDFPage.get_pages(fp, check_extractable=False, ):
                        interpreter.process_page(page)
                        temps = StringIO()
                        device2 = TextConverter(rsrcmgr, temps, laparams=laparams)
                        interpreter2 = PDFPageInterpreter(rsrcmgr, device2)
                        interpreter2.process_page(page)
                        per_hal.append(temps.getvalue())
                    headss = self.clean_head_foot(per_hal)
                    text = headss
                except:
                    for page in PDFPage.get_pages(fp, check_extractable=False, ):
                        interpreter.process_page(page)
                    text = output_string.getvalue()
                text = str(re.sub(r'[^\x00-\x7F“”]+', ' ', text))
                gc.collect()
                return text