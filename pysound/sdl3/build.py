from cffi import FFI

ffibuilder = FFI()

ffibuilder.set_source(
    'pysound.sdl3._sdl3',
    '#include <SDL3/SDL.h>',
    libraries=['SDL3'],
)

ffibuilder.cdef(
    r"""
    typedef unsigned char Uint8;
    typedef unsigned short Uint16;
    typedef unsigned int Uint32;
    typedef unsigned long long Uint64;
    typedef int Sint32;

    typedef Uint32 SDL_InitFlags;
    typedef Uint64 SDL_WindowFlags;
    typedef Uint32 SDL_WindowID;
    typedef Uint32 SDL_KeyboardID;
    typedef Uint32 SDL_MouseID;
    typedef Uint32 SDL_MouseButtonFlags;
    typedef Uint32 SDL_Keycode;
    typedef Uint16 SDL_Keymod;
    typedef int SDL_EventType;
    typedef int SDL_Scancode;
    typedef int SDL_MouseWheelDirection;
    typedef int SDL_PixelFormat;
    typedef int SDL_TextureAccess;
    typedef Uint32 SDL_BlendMode;

    typedef struct SDL_Window SDL_Window;
    typedef struct SDL_Renderer SDL_Renderer;
    typedef struct SDL_Texture SDL_Texture;
    typedef struct SDL_Surface SDL_Surface;
    typedef struct SDL_Rect { int x, y, w, h; } SDL_Rect;

    typedef struct SDL_FRect {
        float x;
        float y;
        float w;
        float h;
    } SDL_FRect;

    typedef struct SDL_WindowEvent {
        SDL_EventType type;
        Uint32 reserved;
        Uint64 timestamp;
        SDL_WindowID windowID;
        Sint32 data1;
        Sint32 data2;
    } SDL_WindowEvent;

    typedef struct SDL_KeyboardEvent {
        SDL_EventType type;
        Uint32 reserved;
        Uint64 timestamp;
        SDL_WindowID windowID;
        SDL_KeyboardID which;
        SDL_Scancode scancode;
        SDL_Keycode key;
        SDL_Keymod mod;
        Uint16 raw;
        _Bool down;
        _Bool repeat;
    } SDL_KeyboardEvent;

    typedef struct SDL_TextInputEvent {
        SDL_EventType type;
        Uint32 reserved;
        Uint64 timestamp;
        SDL_WindowID windowID;
        const char *text;
    } SDL_TextInputEvent;

    typedef struct SDL_MouseMotionEvent {
        SDL_EventType type;
        Uint32 reserved;
        Uint64 timestamp;
        SDL_WindowID windowID;
        SDL_MouseID which;
        SDL_MouseButtonFlags state;
        float x;
        float y;
        float xrel;
        float yrel;
    } SDL_MouseMotionEvent;

    typedef struct SDL_MouseButtonEvent {
        SDL_EventType type;
        Uint32 reserved;
        Uint64 timestamp;
        SDL_WindowID windowID;
        SDL_MouseID which;
        Uint8 button;
        _Bool down;
        Uint8 clicks;
        Uint8 padding;
        float x;
        float y;
    } SDL_MouseButtonEvent;

    typedef struct SDL_MouseWheelEvent {
        SDL_EventType type;
        Uint32 reserved;
        Uint64 timestamp;
        SDL_WindowID windowID;
        SDL_MouseID which;
        float x;
        float y;
        SDL_MouseWheelDirection direction;
        float mouse_x;
        float mouse_y;
        Sint32 integer_x;
        Sint32 integer_y;
    } SDL_MouseWheelEvent;

    typedef union SDL_Event {
        Uint32 type;
        SDL_WindowEvent window;
        SDL_KeyboardEvent key;
        SDL_TextInputEvent text;
        SDL_MouseMotionEvent motion;
        SDL_MouseButtonEvent button;
        SDL_MouseWheelEvent wheel;
        ...;
    } SDL_Event;

    #define SDL_INIT_VIDEO ...
    #define SDL_WINDOW_HIDDEN ...
    #define SDL_WINDOW_RESIZABLE ...
    #define SDL_TEXTUREACCESS_STREAMING ...
    #define SDL_PIXELFORMAT_ARGB8888 ...
    #define SDL_BLENDMODE_NONE ...
    #define SDL_BLENDMODE_BLEND_PREMULTIPLIED ...
    #define SDL_BUTTON_LEFT ...
    #define SDL_MOUSEWHEEL_FLIPPED ...

    #define SDL_EVENT_QUIT ...
    #define SDL_EVENT_WINDOW_FIRST ...
    #define SDL_EVENT_WINDOW_LAST ...
    #define SDL_EVENT_WINDOW_EXPOSED ...
    #define SDL_EVENT_WINDOW_RESIZED ...
    #define SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED ...
    #define SDL_EVENT_WINDOW_MOUSE_LEAVE ...
    #define SDL_EVENT_WINDOW_FOCUS_GAINED ...
    #define SDL_EVENT_WINDOW_FOCUS_LOST ...
    #define SDL_EVENT_WINDOW_CLOSE_REQUESTED ...
    #define SDL_EVENT_KEY_DOWN ...
    #define SDL_EVENT_KEY_UP ...
    #define SDL_EVENT_TEXT_INPUT ...
    #define SDL_EVENT_MOUSE_MOTION ...
    #define SDL_EVENT_MOUSE_BUTTON_DOWN ...
    #define SDL_EVENT_MOUSE_BUTTON_UP ...
    #define SDL_EVENT_MOUSE_WHEEL ...

    _Bool SDL_Init(SDL_InitFlags flags);
    void SDL_QuitSubSystem(SDL_InitFlags flags);
    const char *SDL_GetError(void);
    _Bool SDL_SetHint(const char *name, const char *value);

    SDL_Window *SDL_CreateWindow(const char *title, int w, int h, SDL_WindowFlags flags);
    void SDL_DestroyWindow(SDL_Window *window);
    _Bool SDL_ShowWindow(SDL_Window *window);
    SDL_WindowID SDL_GetWindowID(SDL_Window *window);
    _Bool SDL_GetWindowPosition(SDL_Window *window, int *x, int *y);
    _Bool SDL_SetWindowPosition(SDL_Window *window, int x, int y);
    _Bool SDL_GetWindowSize(SDL_Window *window, int *w, int *h);
    _Bool SDL_GetWindowSizeInPixels(SDL_Window *window, int *w, int *h);
    _Bool SDL_SetWindowSize(SDL_Window *window, int w, int h);
    _Bool SDL_SetWindowParent(SDL_Window *window, SDL_Window *parent);
    _Bool SDL_GetWindowBordersSize(SDL_Window *window, int *top, int *left, int *bottom, int *right);
    _Bool SDL_StartTextInput(SDL_Window *window);
    _Bool SDL_StopTextInput(SDL_Window *window);

    SDL_Surface *SDL_GetWindowSurface(SDL_Window *window);
    _Bool SDL_UpdateWindowSurface(SDL_Window *window);
    SDL_Surface *SDL_CreateSurfaceFrom(int w, int h, SDL_PixelFormat format, void *pixels, int pitch);
    void SDL_DestroySurface(SDL_Surface *surface);
    _Bool SDL_SetSurfaceBlendMode(SDL_Surface *surface, SDL_BlendMode blendMode);
    _Bool SDL_BlitSurface(SDL_Surface *src, const SDL_Rect *srcrect,
                          SDL_Surface *dst, const SDL_Rect *dstrect);
    Uint32 SDL_MapSurfaceRGB(SDL_Surface *surface, Uint8 r, Uint8 g, Uint8 b);
    _Bool SDL_FillSurfaceRects(SDL_Surface *dst, const SDL_Rect *rects, int count, Uint32 color);

    SDL_Renderer *SDL_CreateRenderer(SDL_Window *window, const char *name);
    void SDL_DestroyRenderer(SDL_Renderer *renderer);
    SDL_Texture *SDL_CreateTexture(
        SDL_Renderer *renderer,
        SDL_PixelFormat format,
        SDL_TextureAccess access,
        int w,
        int h
    );
    void SDL_DestroyTexture(SDL_Texture *texture);
    _Bool SDL_SetTextureBlendMode(SDL_Texture *texture, SDL_BlendMode blendMode);
    _Bool SDL_UpdateTexture(
        SDL_Texture *texture,
        const SDL_Rect *rect,
        const void *pixels,
        int pitch
    );
    _Bool SDL_RenderTexture(
        SDL_Renderer *renderer,
        SDL_Texture *texture,
        const SDL_FRect *srcrect,
        const SDL_FRect *dstrect
    );
    _Bool SDL_SetRenderDrawColor(
        SDL_Renderer *renderer,
        Uint8 r,
        Uint8 g,
        Uint8 b,
        Uint8 a
    );
    _Bool SDL_RenderRect(SDL_Renderer *renderer, const SDL_FRect *rect);
    _Bool SDL_RenderPresent(SDL_Renderer *renderer);

    _Bool SDL_PollEvent(SDL_Event *event);
    _Bool SDL_WaitEvent(SDL_Event *event);
    _Bool SDL_WaitEventTimeout(SDL_Event *event, Sint32 timeoutMS);
    _Bool SDL_PushEvent(SDL_Event *event);

    _Bool SDL_SetClipboardText(const char *text);
    char *SDL_GetClipboardText(void);
    void SDL_free(void *mem);
    """
)

if __name__ == '__main__':
    ffibuilder.compile(verbose=True)
