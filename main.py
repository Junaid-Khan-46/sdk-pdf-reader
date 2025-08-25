from pypdf import PdfReader
from langchain_community.document_loaders import PyPDFLoader

def main():
    loader = PyPDFLoader("./resume.pdf")
    pages = []
    for page in loader.lazy_load():
        pages.append(page)
    print(pages)
    # print("Hello, World!")

if __name__ == "__main__":
    main()