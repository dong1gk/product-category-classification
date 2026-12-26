#!/bin/bash
# Render the submission PDF from the Word source. Needs LibreOffice and the "Noto Sans CJK KR" fonts (Regular, Bold).
# Without the fonts the text is substituted and page breaks move. Set SOFFICE if soffice is not on PATH.
set -e; cd "$(dirname "$0")/../submission"
"${SOFFICE:-soffice}" --headless --convert-to pdf product_classification_ko.docx
