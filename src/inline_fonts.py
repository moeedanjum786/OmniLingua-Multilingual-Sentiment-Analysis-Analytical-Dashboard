import base64
import re

with open('public/webfonts/fa-solid-900.woff2', 'rb') as f:
    solid_b64 = base64.b64encode(f.read()).decode('utf-8')

with open('public/webfonts/fa-brands-400.woff2', 'rb') as f:
    brands_b64 = base64.b64encode(f.read()).decode('utf-8')

with open('public/font-awesome.min.css', 'r', encoding='utf-8') as f:
    css = f.read()

# Replace any src:url(...) with base64 data uri for Solid 900
css = re.sub(
    r'src:url\(webfonts/fa-solid-900\.woff2\)[^;]+;',
    f'src:url(data:font/woff2;base64,{solid_b64}) format("woff2");',
    css
)

css = re.sub(
    r'src:url\(webfonts/fa-brands-400\.woff2\)[^;]+;',
    f'src:url(data:font/woff2;base64,{brands_b64}) format("woff2");',
    css
)

with open('public/font-awesome.min.css', 'w', encoding='utf-8') as f:
    f.write(css)

print("FontAwesome CSS updated with inline Base64 WOFF2 fonts successfully!")
